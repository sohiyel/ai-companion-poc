"""Async service for processing and storing extracted facts."""

import asyncio
import inspect
import logging
from asyncio import Queue
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

from src.agents.fact_extractor import FactExtractionAgent
from src.agents.fact_updater import FactUpdaterAgent
from src.db.database import DatabaseManager
from src.db.models import ConflictStatus, FactHistory, UserFact
from src.utils.tracing import create_trace_metadata

try:  # pragma: no cover - optional dependency
    from langsmith.run_helpers import traceable  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    # Fallback decorator if langsmith not available
    def traceable(name=None, run_type=None):  # type: ignore
        def decorator(func):  # type: ignore
            return func

        return decorator


class FactProcessingTask:
    """Task for fact processing queue."""

    def __init__(
        self,
        user_id: str,
        conversation_id: str,
        message: str,
        context: dict[str, Any],
    ):
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.message = message
        self.context = context
        self.timestamp = datetime.now(UTC)


class FactProcessorService:
    """
    Service for asynchronous fact extraction and storage.

    Processes facts in the background without blocking conversation flow.
    """

    def __init__(
        self,
        database_manager: DatabaseManager | None = None,
        confidence_decay_factor: float = 0.95,
        max_queue_size: int = 100,
        fact_extractor_model: str | None = None,
        embedding_service: Any | None = None,
        generate_embeddings: bool = True,
        enable_fact_updating: bool = True,
    ):
        """
        Initialize the fact processor service.

        Args:
            database_manager: Database manager instance
            confidence_decay_factor: Daily decay factor for confidence scores
            max_queue_size: Maximum size of processing queue
            fact_extractor_model: LLM model to use for fact extraction
            embedding_service: Service for generating embeddings
            generate_embeddings: Whether to generate embeddings for facts
            enable_fact_updating: Whether to enable fact updating agent
        """
        self.db_manager = database_manager
        self.confidence_decay_factor = confidence_decay_factor
        self.fact_extractor = FactExtractionAgent(model=fact_extractor_model)
        self.fact_updater = (
            FactUpdaterAgent(model=fact_extractor_model)
            if enable_fact_updating
            else None
        )
        self.embedding_service = embedding_service
        self.generate_embeddings = generate_embeddings

        # Processing queue
        self.processing_queue: Queue[FactProcessingTask] = Queue(maxsize=max_queue_size)
        self.worker_task: asyncio.Task | None = None
        self.is_running = False

        # Statistics
        self.stats = {
            "facts_processed": 0,
            "facts_stored": 0,
            "facts_updated": 0,
            "facts_deprecated": 0,
            "conflicts_flagged": 0,
            "processing_errors": 0,
            "embeddings_generated": 0,
        }

    async def start(self):
        """Start the background processing worker."""
        if not self.is_running:
            self.is_running = True
            self.worker_task = asyncio.create_task(self._process_queue())
            logger.info("Fact processor service started")

    async def stop(self):
        """Stop the background processing worker."""
        if not self.is_running:
            return

        self.is_running = False

        if self.worker_task:
            # Wait for queue to drain and worker to finish
            await self.processing_queue.join()
            await self.worker_task
            self.worker_task = None

        logger.info("Fact processor service stopped")

    async def queue_extraction(
        self,
        user_id: str,
        conversation_id: str,
        message: str,
        context: dict[str, Any],
    ) -> bool:
        """
        Queue a fact extraction task.

        Args:
            user_id: User identifier
            conversation_id: Conversation identifier
            message: Message to extract facts from
            context: Conversation context

        Returns:
            True if queued successfully, False if queue is full
        """
        if self.processing_queue.full():
            logger.warning(
                f"Fact processing queue is full, skipping extraction for user {user_id}"
            )
            return False

        task = FactProcessingTask(user_id, conversation_id, message, context)

        try:
            await self.processing_queue.put(task)
            return True
        except asyncio.QueueFull:
            return False

    async def _process_queue(self):
        """Background worker to process fact extraction tasks."""
        while self.is_running or not self.processing_queue.empty():
            try:
                task = await asyncio.wait_for(self.processing_queue.get(), timeout=1.0)
            except TimeoutError:
                if not self.is_running and self.processing_queue.empty():
                    break
                continue
            except RuntimeError as exc:
                if "Event loop is closed" in str(exc):
                    break
                raise

            try:
                await self._process_task(task)
            finally:
                self.processing_queue.task_done()

    @traceable(name="fact_processor_task", run_type="chain")
    async def _process_task(self, task: FactProcessingTask):
        """
        Process a single fact extraction task.

        Args:
            task: The task to process
        """
        try:
            # Add metadata for tracing linkage using centralized utility
            extraction_metadata = create_trace_metadata(
                user_id=task.user_id,
                conversation_id=task.conversation_id,
                message_length=len(task.message),
                timestamp=task.timestamp.isoformat(),
            )

            # Extract facts using the agent (tracing metadata will be inherited)
            response = await self.fact_extractor.aprocess(task.message, task.context)

            # Get extracted facts from response metadata
            facts_data = response.metadata.get("facts", [])

            # Get existing facts for comparison if fact updater is enabled
            # Prefer using pre-retrieved facts from context_retriever to avoid duplicate queries
            retrieved_facts = task.context.get("retrieved_facts", [])

            # If no pre-retrieved facts, fetch them now
            # This happens when context_retriever is disabled or failed
            if not retrieved_facts and self.fact_updater and self.db_manager:
                try:
                    # Use semantic search if available to get relevant facts
                    # Otherwise fall back to top facts by confidence
                    if self.embedding_service and hasattr(self, "semantic_search_facts"):
                        facts_with_scores = await self.semantic_search_facts(
                            user_id=task.user_id,
                            query=task.message,
                            k=20,  # Get top 20 most relevant facts
                            min_confidence=0.1,
                            min_similarity=0.1,  # Low threshold to catch potential contradictions
                        )
                        existing_facts = [fact for fact, score in facts_with_scores]
                    else:
                        # Fallback: get top facts by confidence
                        existing_facts = await self.get_user_facts(
                            task.user_id, min_confidence=0.1, limit=20
                        )

                    retrieved_facts = [
                        {
                            "id": fact.id,
                            "type": fact.fact_type,
                            "category": fact.fact_category,
                            "key": fact.fact_key,
                            "value": fact.fact_value,
                            "confidence": fact.confidence_score,
                        }
                        for fact in existing_facts
                        if not fact.is_deprecated
                    ]
                except Exception as e:
                    logger.error(f"Failed to retrieve existing facts for update: {e}", exc_info=True)

            # Run fact updater if we have retrieved facts and either:
            # 1. New extracted facts to compare, or
            # 2. A message that might contradict existing facts
            if self.fact_updater and retrieved_facts:
                update_context = {
                    "extracted_facts": facts_data,
                    "retrieved_facts": retrieved_facts,
                    "conversation_history": task.context.get(
                        "conversation_history", []
                    ),
                }
                update_response = await self.fact_updater.aprocess(
                    task.message, update_context
                )

                # Apply update actions
                actions = update_response.metadata.get("actions", [])
                if actions:
                    await self._apply_update_actions(
                        task.user_id, task.conversation_id, actions
                    )

            # Store or update facts if any were extracted
            if facts_data and self.db_manager:
                await self._store_facts(
                    task.user_id,
                    task.conversation_id,
                    facts_data,
                )

            self.stats["facts_processed"] += len(facts_data)

        except Exception as e:
            logger.error(f"Error extracting facts for user {task.user_id}: {e}", exc_info=True)
            self.stats["processing_errors"] += 1

    @traceable(name="fact_storage", run_type="tool")
    async def _generate_fact_embedding(self, fact_data: dict[str, Any]) -> list[float] | None:
        """
        Generate embedding for a fact.

        Args:
            fact_data: Fact data dictionary

        Returns:
            Embedding vector or None if generation fails/disabled
        """
        if not self.generate_embeddings or not self.embedding_service:
            return None

        try:
            # Create text representation of fact for embedding
            fact_text = f"{fact_data['fact_key']}: {fact_data['fact_value']}"
            if fact_data.get("fact_category"):
                fact_text += f" ({fact_data['fact_category']})"

            result = await self.embedding_service.generate_embedding(fact_text)
            self.stats["embeddings_generated"] += 1
            return result.embedding
        except Exception as e:
            logger.error(f"Failed to generate fact embedding: {e}", exc_info=True)
            return None

    async def _store_facts(
        self,
        user_id: str,
        conversation_id: str,
        facts_data: list[dict[str, Any]],
    ):
        """
        Store or update facts in the database.

        Args:
            user_id: User identifier
            conversation_id: Conversation identifier
            facts_data: List of fact dictionaries
        """
        session_context = await self._get_session_context()
        async with session_context as session:
            for fact_data in facts_data:
                await self._store_single_fact(
                    session,
                    user_id,
                    conversation_id,
                    fact_data,
                )

    async def _store_single_fact(
        self,
        session: AsyncSession,
        user_id: str,
        conversation_id: str,
        fact_data: dict[str, Any],
    ):
        """
        Store or update a single fact.

        Args:
            session: Database session
            user_id: User identifier
            conversation_id: Conversation identifier
            fact_data: Fact data dictionary
        """
        try:
            # Check if fact already exists
            stmt = select(UserFact).where(
                and_(
                    UserFact.user_id == user_id,
                    UserFact.fact_type == fact_data["fact_type"],
                    UserFact.fact_key == fact_data["fact_key"],
                )
            )
            result = await session.execute(stmt)
            existing_fact_candidate = result.scalar_one_or_none()
            existing_fact = (
                await existing_fact_candidate
                if inspect.isawaitable(existing_fact_candidate)
                else existing_fact_candidate
            )

            if existing_fact is not None and not isinstance(existing_fact, UserFact):
                existing_fact = None

            if existing_fact:
                # Apply decay to existing confidence
                days_elapsed = (
                    datetime.now(UTC) - existing_fact.last_updated
                ).total_seconds() / 86400
                existing_fact.apply_decay(self.confidence_decay_factor, days_elapsed)

                confidence_before = existing_fact.confidence_score
                value_changed = existing_fact.fact_value != fact_data["fact_value"]

                updated_confidence = existing_fact.update_confidence(
                    fact_data["confidence_score"]
                )

                if value_changed:
                    existing_fact.fact_value = fact_data["fact_value"]
                    # Regenerate embedding if value changed
                    embedding = await self._generate_fact_embedding(fact_data)
                    if embedding is not None:
                        existing_fact.embedding = embedding

                existing_fact.source_conversation_id = conversation_id
                existing_fact.last_updated = datetime.now(UTC)

                history = FactHistory(
                    fact_id=existing_fact.id,
                    confidence_before=confidence_before,
                    confidence_after=updated_confidence,
                    change_reason=(
                        "value_update" if value_changed else "new_observation"
                    ),
                    change_details=f"Updated from conversation {conversation_id}",
                    conversation_id=conversation_id,
                )

                await self._maybe_await(session.add(history))
                self.stats["facts_updated"] += 1

            else:
                # Generate embedding for new fact
                embedding = await self._generate_fact_embedding(fact_data)

                # Create new fact
                new_fact = UserFact(
                    user_id=user_id,
                    fact_type=fact_data["fact_type"],
                    fact_category=fact_data.get("fact_category"),
                    fact_key=fact_data["fact_key"],
                    fact_value=fact_data["fact_value"],
                    confidence_score=fact_data["confidence_score"],
                    source_conversation_id=conversation_id,
                    extraction_context=fact_data.get("reasoning", ""),
                    embedding=embedding,
                )

                await self._maybe_await(session.add(new_fact))

                # Create initial history
                await session.flush()  # Get the ID
                history = FactHistory(
                    fact_id=new_fact.id,
                    confidence_before=0.0,
                    confidence_after=fact_data["confidence_score"],
                    change_reason="initial_extraction",
                    change_details=f"Extracted from conversation {conversation_id}",
                    conversation_id=conversation_id,
                )
                await self._maybe_await(session.add(history))

                self.stats["facts_stored"] += 1

            await session.commit()

        except Exception as e:
            logger.error(f"Error storing fact: {e}", exc_info=True)
            await session.rollback()
            raise

    async def apply_global_decay(self):
        """Apply confidence decay to all facts (run periodically)."""
        if not self.db_manager:
            return

        session_context = await self._get_session_context()
        async with session_context as session:
            # Get all facts
            stmt = select(UserFact)
            result = await session.execute(stmt)
            facts = result.scalars().all()

            for fact in facts:
                # Calculate days since last update
                days_elapsed = (
                    datetime.now(UTC) - fact.last_updated
                ).total_seconds() / 86400

                if days_elapsed > 1:  # Only decay if more than a day old
                    old_confidence = fact.confidence_score
                    fact.apply_decay(self.confidence_decay_factor, days_elapsed)

                    # Record decay in history
                    history = FactHistory(
                        fact_id=fact.id,
                        confidence_before=old_confidence,
                        confidence_after=fact.confidence_score,
                        change_reason="decay",
                        change_details=f"Applied {days_elapsed:.1f} days of decay",
                    )
                    await self._maybe_await(session.add(history))

            await session.commit()

    async def get_user_facts(
        self,
        user_id: str,
        min_confidence: float = 0.3,
        limit: int | None = None,
    ) -> list[UserFact]:
        """
        Get facts for a user above minimum confidence.

        Args:
            user_id: User identifier
            min_confidence: Minimum confidence threshold
            limit: Maximum number of facts to return (optional)

        Returns:
            List of user facts
        """
        if not self.db_manager:
            return []

        session_context = await self._get_session_context()
        async with session_context as session:
            stmt = (
                select(UserFact)
                .where(
                    and_(
                        UserFact.user_id == user_id,
                        UserFact.confidence_score >= min_confidence,
                    )
                )
                .order_by(UserFact.confidence_score.desc())
            )

            if limit is not None:
                stmt = stmt.limit(limit)

            result = await session.execute(stmt)
            facts = result.scalars().all()

            # Detach from session
            for fact in facts:
                await self._maybe_await(session.expunge(fact))

            return facts

    @traceable(name="fact_semantic_search", run_type="retriever")
    async def semantic_search_facts(
        self,
        user_id: str,
        query: str,
        k: int = 10,
        min_confidence: float = 0.3,
        min_similarity: float = 0.5,
    ) -> list[tuple[UserFact, float]]:
        """
        Search for relevant facts using semantic similarity.

        Args:
            user_id: User identifier
            query: Search query
            k: Number of results to return
            min_confidence: Minimum confidence threshold for facts
            min_similarity: Minimum similarity threshold (0.0 to 1.0)

        Returns:
            List of (fact, similarity_score) tuples, ordered by relevance
        """
        if not self.db_manager or not self.embedding_service:
            return []

        try:
            # Generate query embedding
            result = await self.embedding_service.generate_embedding(query)
            query_embedding = result.embedding
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}", exc_info=True)
            return []

        session_context = await self._get_session_context()
        async with session_context as session:
            # Build query with vector similarity
            # pgvector uses cosine distance (1 - cosine_similarity)
            # We convert to similarity for easier interpretation
            from sqlalchemy import desc

            stmt = (
                select(
                    UserFact,
                    (1 - UserFact.embedding.cosine_distance(query_embedding)).label(
                        "similarity"
                    ),
                )
                .where(
                    and_(
                        UserFact.user_id == user_id,
                        UserFact.confidence_score >= min_confidence,
                        UserFact.embedding.isnot(None),
                    )
                )
                .where(
                    (1 - UserFact.embedding.cosine_distance(query_embedding))
                    >= min_similarity
                )
                .order_by(
                    desc(1 - UserFact.embedding.cosine_distance(query_embedding))
                )
                .limit(k)
            )

            result = await session.execute(stmt)
            rows = result.all()

            # Detach from session and return
            facts_with_scores = []
            for row in rows:
                fact = row[0]
                similarity = row[1]
                await self._maybe_await(session.expunge(fact))
                facts_with_scores.append((fact, similarity))

            return facts_with_scores

    async def _apply_update_actions(
        self,
        user_id: str,
        conversation_id: str,
        actions: list[dict[str, Any]],
    ) -> None:
        """
        Apply fact update actions from the fact updater agent.

        Args:
            user_id: User identifier
            conversation_id: Conversation identifier
            actions: List of update action dictionaries
        """
        if not self.db_manager:
            return

        session_context = await self._get_session_context()
        async with session_context as session:
            try:
                # Use explicit transaction for all actions
                for action_data in actions:
                    try:
                        action_type = action_data.get("action")
                        existing_fact_key = action_data.get("existing_fact_key")

                        # Find the existing fact
                        stmt = select(UserFact).where(
                            and_(
                                UserFact.user_id == user_id,
                                UserFact.fact_key == existing_fact_key,
                                UserFact.is_deprecated == False,
                            )
                        )
                        result = await session.execute(stmt)
                        existing_fact_candidate = result.scalar_one_or_none()
                        existing_fact = (
                            await existing_fact_candidate
                            if inspect.isawaitable(existing_fact_candidate)
                            else existing_fact_candidate
                        )

                        if not existing_fact or not isinstance(existing_fact, UserFact):
                            logger.warning(
                                f"Could not find existing fact with key: {existing_fact_key}"
                            )
                            continue

                        # Apply the action
                        if action_type == "deprecate":
                            await self._deprecate_fact(
                                session,
                                existing_fact,
                                conversation_id,
                                action_data.get("reasoning", "Deprecated by updater"),
                            )
                            self.stats["facts_deprecated"] += 1

                        elif action_type == "update":
                            await self._update_fact_value(
                                session,
                                existing_fact,
                                action_data.get("updated_value"),
                                conversation_id,
                                action_data.get("reasoning", "Updated by updater"),
                            )
                            self.stats["facts_updated"] += 1

                        elif action_type == "flag_conflict":
                            await self._flag_fact_conflict(
                                session,
                                existing_fact,
                                conversation_id,
                                action_data.get("reasoning", "Conflict detected"),
                            )
                            self.stats["conflicts_flagged"] += 1

                        elif action_type == "merge":
                            await self._merge_facts(
                                session,
                                existing_fact,
                                action_data.get("updated_value"),
                                conversation_id,
                                action_data.get("reasoning", "Merged by updater"),
                            )
                            self.stats["facts_updated"] += 1

                    except Exception as e:
                        logger.error(
                            f"Failed to apply update action {action_type}: {e}",
                            exc_info=True,
                        )
                        # Continue with other actions but don't fail entire batch

                # Commit all changes in one transaction
                await session.commit()
            except Exception as e:
                logger.error(f"Transaction failed, rolling back: {e}", exc_info=True)
                await session.rollback()
                raise

    async def _deprecate_fact(
        self,
        session: AsyncSession,
        fact: UserFact,
        conversation_id: str,
        reason: str,
    ) -> None:
        """
        Deprecate a fact.

        Args:
            session: Database session
            fact: Fact to deprecate
            conversation_id: Conversation that triggered deprecation
            reason: Reason for deprecation
        """
        old_confidence = fact.confidence_score
        fact.deprecate()

        # Create history entry
        history = FactHistory(
            fact_id=fact.id,
            confidence_before=old_confidence,
            confidence_after=fact.confidence_score,
            change_reason="deprecation",
            change_details=reason,
            conversation_id=conversation_id,
        )
        await self._maybe_await(session.add(history))

        logger.info(f"Deprecated fact: {fact.fact_key} (reason: {reason})")

    async def _update_fact_value(
        self,
        session: AsyncSession,
        fact: UserFact,
        new_value: str,
        conversation_id: str,
        reason: str,
    ) -> None:
        """
        Update a fact's value.

        Args:
            session: Database session
            fact: Fact to update
            new_value: New fact value
            conversation_id: Conversation that triggered update
            reason: Reason for update
        """
        old_value = fact.fact_value
        old_confidence = fact.confidence_score

        fact.fact_value = new_value
        fact.last_updated = datetime.now(UTC)
        fact.source_conversation_id = conversation_id

        # Regenerate embedding if value changed
        if self.generate_embeddings and self.embedding_service:
            fact_data = {
                "fact_key": fact.fact_key,
                "fact_value": new_value,
                "fact_category": fact.fact_category,
            }
            embedding = await self._generate_fact_embedding(fact_data)
            if embedding:
                fact.embedding = embedding

        # Create history entry
        history = FactHistory(
            fact_id=fact.id,
            confidence_before=old_confidence,
            confidence_after=fact.confidence_score,
            change_reason="value_update",
            change_details=f"{reason} (old: {old_value}, new: {new_value})",
            conversation_id=conversation_id,
        )
        await self._maybe_await(session.add(history))

        logger.info(f"Updated fact: {fact.fact_key} from '{old_value}' to '{new_value}'")

    async def _flag_fact_conflict(
        self,
        session: AsyncSession,
        fact: UserFact,
        conversation_id: str,
        reason: str,
    ) -> None:
        """
        Flag a fact as having a potential conflict.

        Args:
            session: Database session
            fact: Fact to flag
            conversation_id: Conversation that triggered conflict
            reason: Reason for conflict
        """
        old_confidence = fact.confidence_score
        fact.conflict_status = ConflictStatus.POTENTIAL

        # Reduce confidence
        fact.confidence_score = max(0.1, fact.confidence_score * 0.7)
        fact.last_updated = datetime.now(UTC)

        # Create history entry
        history = FactHistory(
            fact_id=fact.id,
            confidence_before=old_confidence,
            confidence_after=fact.confidence_score,
            change_reason="conflict_flagged",
            change_details=reason,
            conversation_id=conversation_id,
        )
        await self._maybe_await(session.add(history))

        logger.info(f"Flagged conflict for fact: {fact.fact_key} (reason: {reason})")

    async def _merge_facts(
        self,
        session: AsyncSession,
        fact: UserFact,
        merged_value: str,
        conversation_id: str,
        reason: str,
    ) -> None:
        """
        Merge new information into existing fact.

        Args:
            session: Database session
            fact: Fact to merge into
            merged_value: Merged fact value
            conversation_id: Conversation that triggered merge
            reason: Reason for merge
        """
        old_value = fact.fact_value
        old_confidence = fact.confidence_score

        fact.fact_value = merged_value
        fact.confidence_score = min(1.0, fact.confidence_score + 0.1)  # Boost confidence
        fact.last_updated = datetime.now(UTC)
        fact.source_conversation_id = conversation_id

        # Regenerate embedding
        if self.generate_embeddings and self.embedding_service:
            fact_data = {
                "fact_key": fact.fact_key,
                "fact_value": merged_value,
                "fact_category": fact.fact_category,
            }
            embedding = await self._generate_fact_embedding(fact_data)
            if embedding:
                fact.embedding = embedding

        # Create history entry
        history = FactHistory(
            fact_id=fact.id,
            confidence_before=old_confidence,
            confidence_after=fact.confidence_score,
            change_reason="merge",
            change_details=f"{reason} (old: {old_value}, merged: {merged_value})",
            conversation_id=conversation_id,
        )
        await self._maybe_await(session.add(history))

        logger.info(f"Merged fact: {fact.fact_key} (old: '{old_value}', new: '{merged_value}')")

    def get_stats(self) -> dict[str, Any]:
        """Get service statistics."""
        return {
            **self.stats,
            "queue_size": self.processing_queue.qsize(),
            "is_running": self.is_running,
        }

    async def _get_session_context(self):
        """Resolve database session context, supporting awaitable mocks."""
        if not self.db_manager:
            raise RuntimeError("Database manager is not configured")

        session_context = self.db_manager.get_session()
        if inspect.isawaitable(session_context):
            session_context = await session_context
        return session_context

    @staticmethod
    async def _maybe_await(result: Any) -> None:
        """Await value iff it is awaitable."""
        if inspect.isawaitable(result):
            await result
