"""Context retrieval agent for combining facts, short-term, and long-term memory."""

import asyncio
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from src.agents.base import AgentNode, AgentResponse
from src.db.models import UserFact
from src.services.fact_processor import FactProcessorService
from src.services.long_term_memory import LongTermMemoryService
from src.services.short_term_memory import ShortTermMemoryService

try:  # pragma: no cover - optional dependency
    from langsmith.run_helpers import traceable  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    # Fallback decorator if langsmith not available
    def traceable(name=None, run_type=None):  # type: ignore
        def decorator(func):  # type: ignore
            return func

        return decorator


class RetrievedContext(BaseModel):
    """Container for retrieved context from all sources."""

    # Facts from fact extraction system
    facts: list[dict[str, Any]] = Field(default_factory=list)
    fact_count: int = 0

    # Short-term memory (recent messages from current session)
    short_term_messages: list[dict[str, Any]] = Field(default_factory=list)
    short_term_count: int = 0

    # Long-term memory (semantically similar messages from past conversations)
    long_term_messages: list[dict[str, Any]] = Field(default_factory=list)
    long_term_scores: list[float] = Field(default_factory=list)
    long_term_count: int = 0

    # Summary statistics
    total_context_items: int = 0
    retrieval_time_ms: float = 0.0


class ContextRetrieverAgent(AgentNode):
    """
    Agent responsible for retrieving and combining context from multiple sources.

    This agent queries three different systems in parallel:
    1. Fact extraction system - Categorized user facts
    2. Short-term memory - Recent messages from current session
    3. Long-term memory - Semantically relevant past conversations

    The combined context is then provided to the responding agent.
    """

    def __init__(
        self,
        fact_processor: FactProcessorService | None = None,
        short_term_memory: ShortTermMemoryService | None = None,
        long_term_memory: LongTermMemoryService | None = None,
        long_term_memory_k: int = 5,
        min_fact_confidence: float = 0.3,
        min_semantic_similarity: float = 0.5,
        max_facts: int = 10,
    ):
        """
        Initialize the context retriever agent.

        Args:
            fact_processor: Fact processor service
            short_term_memory: Short-term memory service
            long_term_memory: Long-term memory service
            long_term_memory_k: Number of relevant messages to retrieve from long-term memory
            min_fact_confidence: Minimum confidence for including facts
            min_semantic_similarity: Minimum similarity for long-term memory results
            max_facts: Maximum number of facts to retrieve
        """
        super().__init__()
        self.fact_processor = fact_processor
        self.short_term_memory = short_term_memory
        self.long_term_memory = long_term_memory
        self.long_term_memory_k = long_term_memory_k
        self.min_fact_confidence = min_fact_confidence
        self.min_semantic_similarity = min_semantic_similarity
        self.max_facts = max_facts

    def _calculate_fact_relevance(self, fact: Any, message: str) -> float:
        """
        Calculate relevance score of a fact to the current message.

        Uses simple keyword matching as a proxy for semantic similarity.

        Args:
            fact: UserFact object
            message: Current user message

        Returns:
            Relevance score between 0 and 1
        """
        message_lower = message.lower()

        # Extract words from message (simple tokenization)
        message_words = set(message_lower.split())

        # Combine fact fields for matching
        fact_text = f"{fact.fact_key} {fact.fact_value} {fact.fact_category or ''}".lower()
        fact_words = set(fact_text.split())

        # Calculate word overlap
        if not message_words or not fact_words:
            return 0.0

        overlap = len(message_words & fact_words)
        max_possible = len(message_words)

        if max_possible == 0:
            return 0.0

        # Normalize by message length to get relevance score
        relevance = overlap / max_possible

        # Boost score if key or category matches
        for word in message_words:
            if word in fact.fact_key.lower():
                relevance += 0.2
            if fact.fact_category and word in fact.fact_category.lower():
                relevance += 0.1

        return min(relevance, 1.0)

    @traceable(name="context_retriever_facts", run_type="retriever")
    async def _retrieve_facts(
        self, user_id: str, message: str
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant user facts using semantic search.

        Uses embedding-based similarity if available, falls back to keyword matching.

        Args:
            user_id: User identifier
            message: Current message to match facts against

        Returns:
            List of fact dictionaries sorted by relevance
        """
        if not self.fact_processor:
            return []

        try:
            # Try semantic search first if available
            if hasattr(self.fact_processor, "semantic_search_facts"):
                facts_with_scores = await self.fact_processor.semantic_search_facts(
                    user_id=user_id,
                    query=message,
                    k=self.max_facts,
                    min_confidence=self.min_fact_confidence,
                    min_similarity=0.1,  # Lower threshold for facts than messages
                )

                if facts_with_scores:
                    return [
                        {
                            "id": fact.id,
                            "type": fact.fact_type,
                            "category": fact.fact_category,
                            "key": fact.fact_key,
                            "value": fact.fact_value,
                            "confidence": fact.confidence_score,
                            "relevance": similarity,
                            "source": "fact_extraction",
                        }
                        for fact, similarity in facts_with_scores
                    ]

            # Fallback to keyword-based matching if semantic search unavailable or returned no results
            print("Using keyword-based fact matching as fallback")
            all_facts = await self.fact_processor.get_user_facts(
                user_id, min_confidence=self.min_fact_confidence
            )

            # Calculate relevance scores for each fact
            scored_facts = []
            for fact in all_facts:
                relevance = self._calculate_fact_relevance(fact, message)

                # Combine relevance with confidence for final score
                # Weight: 70% relevance, 30% confidence
                final_score = (0.7 * relevance) + (0.3 * fact.confidence_score)

                scored_facts.append((fact, final_score, relevance))

            # Filter to only facts with some relevance (>0.1) or very high confidence (>0.9)
            relevant_facts = [
                (fact, score, rel)
                for fact, score, rel in scored_facts
                if rel > 0.1 or fact.confidence_score > 0.9
            ]

            # Sort by final score (descending)
            relevant_facts.sort(key=lambda x: x[1], reverse=True)

            # Limit to max_facts
            top_facts = relevant_facts[: self.max_facts]

            return [
                {
                    "id": fact.id,
                    "type": fact.fact_type,
                    "category": fact.fact_category,
                    "key": fact.fact_key,
                    "value": fact.fact_value,
                    "confidence": fact.confidence_score,
                    "relevance": relevance,
                    "source": "fact_extraction",
                }
                for fact, score, relevance in top_facts
            ]

        except Exception as e:
            print(f"Failed to retrieve facts: {e}")
            import traceback
            traceback.print_exc()
            return []

    @traceable(name="context_retriever_short_term", run_type="retriever")
    async def _retrieve_short_term(
        self, conversation_id: str
    ) -> list[dict[str, Any]]:
        """
        Retrieve recent messages from short-term memory.

        Args:
            conversation_id: Conversation identifier

        Returns:
            List of recent message dictionaries
        """
        if not self.short_term_memory:
            return []

        try:
            messages = await self.short_term_memory.get_recent_messages(
                conversation_id
            )

            return [
                {
                    "role": msg.get("role"),
                    "content": msg.get("content"),
                    "timestamp": msg.get("timestamp"),
                    "source": "short_term_memory",
                }
                for msg in messages
            ]

        except Exception as e:
            print(f"Failed to retrieve short-term memory: {e}")
            return []

    @traceable(name="context_retriever_long_term", run_type="retriever")
    async def _retrieve_long_term(
        self, user_id: str, query: str, conversation_id: str
    ) -> tuple[list[dict[str, Any]], list[float]]:
        """
        Retrieve semantically relevant messages from long-term memory.

        Args:
            user_id: User identifier
            query: Current message to find similar past conversations
            conversation_id: Current conversation to exclude

        Returns:
            Tuple of (message dictionaries, similarity scores)
        """
        if not self.long_term_memory:
            return [], []

        try:
            results = await self.long_term_memory.semantic_search(
                user_id=user_id,
                query=query,
                k=self.long_term_memory_k,
                min_similarity=self.min_semantic_similarity,
                exclude_conversation_id=conversation_id,
            )

            messages = []
            scores = []

            for message, similarity in results:
                messages.append(
                    {
                        "role": message.role,
                        "content": message.content,
                        "timestamp": message.timestamp.isoformat(),
                        "conversation_id": message.conversation_id,
                        "agent_name": message.agent_name,
                        "source": "long_term_memory",
                        "similarity": similarity,
                    }
                )
                scores.append(similarity)

            return messages, scores

        except Exception as e:
            print(f"Failed to retrieve long-term memory: {e}")
            return [], []

    @traceable(name="context_retriever_process", run_type="chain")
    async def aprocess(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Retrieve context from all sources in parallel.

        Args:
            message: Current user message
            context: Additional context including user_id and conversation_id

        Returns:
            AgentResponse with retrieved context in metadata
        """
        import time

        start_time = time.time()

        context = context or {}
        user_id = context.get("user_id", "unknown")
        conversation_id = context.get("conversation_id", "unknown")

        # Retrieve from all sources in parallel
        facts_task = self._retrieve_facts(user_id, message)
        short_term_task = self._retrieve_short_term(conversation_id)
        long_term_task = self._retrieve_long_term(user_id, message, conversation_id)

        # Wait for all retrievals to complete
        facts, short_term, (long_term, lt_scores) = await asyncio.gather(
            facts_task, short_term_task, long_term_task
        )

        # Calculate statistics
        retrieval_time_ms = (time.time() - start_time) * 1000
        total_items = len(facts) + len(short_term) + len(long_term)

        # Build retrieved context object
        retrieved_context = RetrievedContext(
            facts=facts,
            fact_count=len(facts),
            short_term_messages=short_term,
            short_term_count=len(short_term),
            long_term_messages=long_term,
            long_term_scores=lt_scores,
            long_term_count=len(long_term),
            total_context_items=total_items,
            retrieval_time_ms=retrieval_time_ms,
        )

        # Create summary for response
        summary_parts = []
        if facts:
            summary_parts.append(f"{len(facts)} facts")
        if short_term:
            summary_parts.append(f"{len(short_term)} recent messages")
        if long_term:
            summary_parts.append(f"{len(long_term)} relevant past messages")

        summary = (
            f"Retrieved {' + '.join(summary_parts)}"
            if summary_parts
            else "No context retrieved"
        )

        return AgentResponse(
            content=summary,
            agent_name="context_retriever",
            metadata={
                "retrieved_context": retrieved_context.model_dump(),
                "retrieval_time_ms": retrieval_time_ms,
                "total_items": total_items,
            },
            timestamp=datetime.now(UTC),
        )

    def process(
        self, message: str, context: dict[str, Any] | None = None
    ) -> AgentResponse:
        """
        Synchronous wrapper for async context retrieval.

        NOTE: Prefer using aprocess() directly when possible.
        This wrapper is kept for backward compatibility.

        Args:
            message: Current user message
            context: Additional context

        Returns:
            AgentResponse with retrieved context
        """
        import asyncio

        # Simply run the async version in a new event loop
        return asyncio.run(self.aprocess(message, context))

    def get_fallback_response(self) -> str:
        """
        Get a fallback response for testing.

        Returns:
            Fallback message
        """
        return "Context retrieval is temporarily unavailable."
