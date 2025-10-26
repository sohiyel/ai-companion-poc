"""Service for managing long-term conversation memory with semantic search."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import and_, desc, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.database import DatabaseManager
from src.db.models import Conversation, ConversationMessage
from src.services.embedding_service import EmbeddingService

try:  # pragma: no cover - optional dependency
    from langsmith.run_helpers import traceable  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    # Fallback decorator if langsmith not available
    def traceable(name=None, run_type=None):  # type: ignore
        def decorator(func):  # type: ignore
            return func

        return decorator


class LongTermMemoryService:
    """
    Service for managing long-term conversation memory.

    Stores conversation messages with embeddings for semantic search across
    all user conversations.
    """

    def __init__(
        self,
        database_manager: DatabaseManager,
        embedding_service: EmbeddingService,
    ):
        """
        Initialize the long-term memory service.

        Args:
            database_manager: Database manager instance
            embedding_service: Embedding service for semantic search
        """
        self.db_manager = database_manager
        self.embedding_service = embedding_service

    @traceable(name="long_term_memory_create_conversation", run_type="tool")
    async def create_conversation(
        self,
        user_id: str,
        conversation_id: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Conversation:
        """
        Create a new conversation.

        Args:
            user_id: User identifier
            conversation_id: Optional conversation ID (generates UUID if not provided)
            title: Optional conversation title
            metadata: Optional metadata dictionary

        Returns:
            Created Conversation object
        """
        async with self.db_manager.get_session() as session:
            conversation = Conversation(
                id=conversation_id or str(uuid.uuid4()),
                user_id=user_id,
                title=title,
                metadata=metadata,
            )

            session.add(conversation)
            await session.commit()
            await session.refresh(conversation)

            return conversation

    @traceable(name="long_term_memory_add_message", run_type="tool")
    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        agent_name: str | None = None,
        routing_confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
        generate_embedding: bool = True,
    ) -> ConversationMessage:
        """
        Add a message to a conversation with optional embedding generation.

        Args:
            conversation_id: Conversation identifier
            role: Message role ('user' or 'assistant')
            content: Message content
            agent_name: Agent name (for assistant messages)
            routing_confidence: Routing confidence (for assistant messages)
            metadata: Optional metadata
            generate_embedding: Whether to generate embedding for semantic search

        Returns:
            Created ConversationMessage object
        """
        # Generate embedding if requested
        embedding = None
        if generate_embedding:
            try:
                result = await self.embedding_service.generate_embedding(content)
                embedding = result.embedding
            except Exception as e:
                print(f"Failed to generate embedding: {e}")
                # Continue without embedding

        async with self.db_manager.get_session() as session:
            # Get conversation to update metadata
            stmt = select(Conversation).where(Conversation.id == conversation_id)
            result = await session.execute(stmt)
            conversation = result.scalar_one_or_none()

            if not conversation:
                raise ValueError(f"Conversation {conversation_id} not found")

            # Create message
            message = ConversationMessage(
                conversation_id=conversation_id,
                role=role,
                content=content,
                embedding=embedding,
                agent_name=agent_name,
                routing_confidence=routing_confidence,
                metadata=metadata,
            )

            session.add(message)

            # Update conversation metadata
            conversation.last_message_at = datetime.now(UTC)
            conversation.message_count += 1

            await session.commit()
            await session.refresh(message)

            return message

    @traceable(name="long_term_memory_semantic_search", run_type="retriever")
    async def semantic_search(
        self,
        user_id: str,
        query: str,
        k: int = 5,
        min_similarity: float = 0.0,
        exclude_conversation_id: str | None = None,
    ) -> list[tuple[ConversationMessage, float]]:
        """
        Search for relevant messages across all user conversations using semantic similarity.

        Args:
            user_id: User identifier
            query: Search query
            k: Number of results to return
            min_similarity: Minimum similarity threshold (0.0 to 1.0)
            exclude_conversation_id: Optionally exclude messages from this conversation

        Returns:
            List of (message, similarity_score) tuples, ordered by relevance
        """
        # Generate query embedding
        try:
            result = await self.embedding_service.generate_embedding(query)
            query_embedding = result.embedding
        except Exception as e:
            raise RuntimeError(f"Failed to generate query embedding: {e}") from e

        async with self.db_manager.get_session() as session:
            # Build query with vector similarity
            # pgvector uses cosine distance (1 - cosine_similarity)
            # We convert to similarity for easier interpretation
            stmt = (
                select(
                    ConversationMessage,
                    (
                        1
                        - ConversationMessage.embedding.cosine_distance(query_embedding)
                    ).label("similarity"),
                )
                .join(Conversation)
                .where(
                    and_(
                        Conversation.user_id == user_id,
                        ConversationMessage.embedding.isnot(None),
                    )
                )
            )

            # Exclude current conversation if requested
            if exclude_conversation_id:
                stmt = stmt.where(
                    ConversationMessage.conversation_id != exclude_conversation_id
                )

            # Filter by minimum similarity and order by relevance
            stmt = (
                stmt.where(
                    (
                        1
                        - ConversationMessage.embedding.cosine_distance(query_embedding)
                    )
                    >= min_similarity
                )
                .order_by(
                    desc(
                        1
                        - ConversationMessage.embedding.cosine_distance(query_embedding)
                    )
                )
                .limit(k)
            )

            result = await session.execute(stmt)
            rows = result.all()

            # Detach from session and return
            messages_with_scores = []
            for row in rows or []:
                message = row[0]
                similarity = float(row[1])
                session.expunge(message)
                messages_with_scores.append((message, similarity))

            return messages_with_scores

    async def get_conversation(
        self, conversation_id: str
    ) -> Conversation | None:
        """
        Get a conversation by ID.

        Args:
            conversation_id: Conversation identifier

        Returns:
            Conversation object or None if not found
        """
        async with self.db_manager.get_session() as session:
            stmt = select(Conversation).where(Conversation.id == conversation_id)
            result = await session.execute(stmt)
            conversation = result.scalar_one_or_none()

            if conversation:
                session.expunge(conversation)

            return conversation

    async def get_user_conversations(
        self,
        user_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Conversation]:
        """
        Get all conversations for a user.

        Args:
            user_id: User identifier
            limit: Maximum number of conversations to return
            offset: Offset for pagination

        Returns:
            List of Conversation objects ordered by last_message_at (newest first)
        """
        async with self.db_manager.get_session() as session:
            stmt = (
                select(Conversation)
                .where(Conversation.user_id == user_id)
                .order_by(desc(Conversation.last_message_at))
                .limit(limit)
                .offset(offset)
            )

            result = await session.execute(stmt)
            conversations = result.scalars().all()

            # Detach from session
            for conv in conversations:
                session.expunge(conv)

            return list(conversations)

    async def get_conversation_messages(
        self,
        conversation_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ConversationMessage]:
        """
        Get messages for a conversation.

        Args:
            conversation_id: Conversation identifier
            limit: Maximum number of messages to return
            offset: Offset for pagination

        Returns:
            List of ConversationMessage objects ordered by timestamp
        """
        async with self.db_manager.get_session() as session:
            stmt = (
                select(ConversationMessage)
                .where(ConversationMessage.conversation_id == conversation_id)
                .order_by(ConversationMessage.timestamp)
                .limit(limit)
                .offset(offset)
            )

            result = await session.execute(stmt)
            messages = result.scalars().all()

            # Detach from session
            for msg in messages:
                session.expunge(msg)

            return list(messages)

    async def update_conversation_title(
        self, conversation_id: str, title: str
    ) -> Conversation:
        """
        Update conversation title.

        Args:
            conversation_id: Conversation identifier
            title: New title

        Returns:
            Updated Conversation object
        """
        async with self.db_manager.get_session() as session:
            stmt = select(Conversation).where(Conversation.id == conversation_id)
            result = await session.execute(stmt)
            conversation = result.scalar_one_or_none()

            if not conversation:
                raise ValueError(f"Conversation {conversation_id} not found")

            conversation.title = title
            await session.commit()
            await session.refresh(conversation)
            session.expunge(conversation)

            return conversation

    async def delete_conversation(self, conversation_id: str) -> bool:
        """
        Delete a conversation and all its messages.

        Args:
            conversation_id: Conversation identifier

        Returns:
            True if deleted, False if not found
        """
        async with self.db_manager.get_session() as session:
            stmt = select(Conversation).where(Conversation.id == conversation_id)
            result = await session.execute(stmt)
            conversation = result.scalar_one_or_none()

            if not conversation:
                return False

            await session.delete(conversation)
            await session.commit()

            return True

    async def get_conversation_count(self, user_id: str) -> int:
        """
        Get total number of conversations for a user.

        Args:
            user_id: User identifier

        Returns:
            Count of conversations
        """
        async with self.db_manager.get_session() as session:
            stmt = select(func.count()).select_from(Conversation).where(
                Conversation.user_id == user_id
            )
            result = await session.execute(stmt)
            count = result.scalar_one()

            return count
