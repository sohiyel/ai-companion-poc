"""Unit tests for LongTermMemoryService."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from src.db.models import Conversation, ConversationMessage
from src.services.long_term_memory import LongTermMemoryService


class TestLongTermMemoryService:
    """Test suite for LongTermMemoryService."""

    @pytest.fixture
    def mock_db_manager(self):
        """Create a mock database manager."""
        manager = MagicMock()
        manager.get_session = MagicMock()
        return manager

    @pytest.fixture
    def mock_embedding_service(self):
        """Create a mock embedding service."""
        service = MagicMock()
        service.generate_embedding = AsyncMock()
        return service

    @pytest.fixture
    def long_term_memory(self, mock_db_manager, mock_embedding_service):
        """Create a long-term memory service."""
        return LongTermMemoryService(
            database_manager=mock_db_manager,
            embedding_service=mock_embedding_service,
        )

    @pytest.mark.asyncio
    async def test_create_conversation_with_id(self, long_term_memory, mock_db_manager):
        """Test creating conversation with provided ID."""
        mock_session = MagicMock()
        mock_session.add = Mock()
        mock_session.commit = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        conversation = await long_term_memory.create_conversation(
            user_id="user123",
            conversation_id="conv456",
            title="Test Conversation",
            metadata={"key": "value"},
        )

        assert conversation.id == "conv456"
        assert conversation.user_id == "user123"
        assert conversation.title == "Test Conversation"
        assert conversation.metadata == {"key": "value"}
        mock_session.add.assert_called_once()
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_conversation_without_id(
        self, long_term_memory, mock_db_manager
    ):
        """Test creating conversation without ID (generates UUID)."""
        mock_session = MagicMock()
        mock_session.add = Mock()
        mock_session.commit = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        conversation = await long_term_memory.create_conversation(user_id="user123")

        assert conversation.id  # Should have generated ID
        assert len(conversation.id) > 0
        assert conversation.user_id == "user123"

    @pytest.mark.asyncio
    async def test_add_message_with_embedding(
        self, long_term_memory, mock_db_manager, mock_embedding_service
    ):
        """Test adding message with embedding generation."""
        # Mock embedding generation
        mock_embedding_result = MagicMock()
        mock_embedding_result.embedding = [0.1, 0.2, 0.3]
        mock_embedding_service.generate_embedding.return_value = mock_embedding_result

        # Mock database session
        mock_session = MagicMock()
        mock_conversation = Conversation(
            id="conv123", user_id="user123", message_count=0
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_conversation
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.add = Mock()
        mock_session.commit = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        message = await long_term_memory.add_message(
            conversation_id="conv123",
            role="user",
            content="Test message",
            agent_name="friend",
            routing_confidence=0.95,
            metadata={"source": "test"},
            generate_embedding=True,
        )

        assert message.conversation_id == "conv123"
        assert message.role == "user"
        assert message.content == "Test message"
        assert message.embedding == [0.1, 0.2, 0.3]
        assert message.agent_name == "friend"
        assert message.routing_confidence == 0.95
        mock_embedding_service.generate_embedding.assert_called_once_with("Test message")
        mock_session.add.assert_called_once()
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_add_message_without_embedding(
        self, long_term_memory, mock_db_manager, mock_embedding_service
    ):
        """Test adding message without embedding generation."""
        mock_session = MagicMock()
        mock_conversation = Conversation(
            id="conv123", user_id="user123", message_count=0
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_conversation
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.add = Mock()
        mock_session.commit = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        message = await long_term_memory.add_message(
            conversation_id="conv123",
            role="user",
            content="Test message",
            generate_embedding=False,
        )

        assert message.embedding is None
        mock_embedding_service.generate_embedding.assert_not_called()

    @pytest.mark.asyncio
    async def test_add_message_embedding_failure(
        self, long_term_memory, mock_db_manager, mock_embedding_service
    ):
        """Test adding message when embedding generation fails."""
        # Mock embedding failure
        mock_embedding_service.generate_embedding.side_effect = Exception("API Error")

        mock_session = MagicMock()
        mock_conversation = Conversation(
            id="conv123", user_id="user123", message_count=0
        )
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_conversation
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.add = Mock()
        mock_session.commit = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        # Should continue without embedding
        message = await long_term_memory.add_message(
            conversation_id="conv123",
            role="user",
            content="Test message",
            generate_embedding=True,
        )

        assert message.embedding is None


    @pytest.mark.asyncio
    async def test_semantic_search(
        self, long_term_memory, mock_db_manager, mock_embedding_service
    ):
        """Test semantic search for messages."""
        # Mock embedding generation
        mock_embedding_result = MagicMock()
        mock_embedding_result.embedding = [0.1, 0.2, 0.3]
        mock_embedding_service.generate_embedding.return_value = mock_embedding_result

        # Mock database results
        mock_session = MagicMock()
        mock_message = ConversationMessage(
            conversation_id="conv1", role="user", content="Similar message"
        )
        # Create a tuple-like mock row
        mock_row = (mock_message, 0.85)

        mock_result = MagicMock()
        mock_result.all.return_value = [mock_row]
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.expunge = Mock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        results = await long_term_memory.semantic_search(
            user_id="user123",
            query="Test query",
            k=5,
            min_similarity=0.7,
            exclude_conversation_id="conv_current",
        )

        assert len(results) == 1
        assert results[0][0].content == "Similar message"
        assert results[0][1] == 0.85
        mock_embedding_service.generate_embedding.assert_called_once_with("Test query")

    @pytest.mark.asyncio
    async def test_semantic_search_embedding_failure(
        self, long_term_memory, mock_embedding_service
    ):
        """Test semantic search when embedding generation fails."""
        mock_embedding_service.generate_embedding.side_effect = Exception("API Error")

        with pytest.raises(RuntimeError, match="Failed to generate query embedding"):
            await long_term_memory.semantic_search(user_id="user123", query="Test query")

    @pytest.mark.asyncio
    async def test_get_conversation(self, long_term_memory, mock_db_manager):
        """Test getting a conversation by ID."""
        mock_session = MagicMock()
        mock_conversation = Conversation(id="conv123", user_id="user123")
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_conversation
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.expunge = Mock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        conversation = await long_term_memory.get_conversation("conv123")

        assert conversation is not None
        assert conversation.id == "conv123"
        mock_session.expunge.assert_called_once_with(mock_conversation)

    @pytest.mark.asyncio
    async def test_get_conversation_not_found(self, long_term_memory, mock_db_manager):
        """Test getting non-existent conversation."""
        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        conversation = await long_term_memory.get_conversation("conv123")

        assert conversation is None

    @pytest.mark.asyncio
    async def test_get_user_conversations(self, long_term_memory, mock_db_manager):
        """Test getting all conversations for a user."""
        mock_session = MagicMock()
        mock_conv1 = Conversation(id="conv1", user_id="user123")
        mock_conv2 = Conversation(id="conv2", user_id="user123")
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [mock_conv1, mock_conv2]
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.expunge = Mock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        conversations = await long_term_memory.get_user_conversations(
            user_id="user123", limit=10, offset=0
        )

        assert len(conversations) == 2
        assert conversations[0].id == "conv1"
        assert conversations[1].id == "conv2"

    @pytest.mark.asyncio
    async def test_get_conversation_messages(self, long_term_memory, mock_db_manager):
        """Test getting messages for a conversation."""
        mock_session = MagicMock()
        mock_msg1 = ConversationMessage(
            conversation_id="conv123", role="user", content="msg1"
        )
        mock_msg2 = ConversationMessage(
            conversation_id="conv123", role="assistant", content="msg2"
        )
        mock_result = MagicMock()
        mock_result.scalars.return_value.all.return_value = [mock_msg1, mock_msg2]
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.expunge = Mock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        messages = await long_term_memory.get_conversation_messages(
            conversation_id="conv123", limit=50, offset=0
        )

        assert len(messages) == 2
        assert messages[0].content == "msg1"
        assert messages[1].content == "msg2"

    @pytest.mark.asyncio
    async def test_update_conversation_title(self, long_term_memory, mock_db_manager):
        """Test updating conversation title."""
        mock_session = MagicMock()
        mock_conversation = Conversation(id="conv123", user_id="user123", title="Old Title")
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_conversation
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.commit = AsyncMock()
        mock_session.refresh = AsyncMock()
        mock_session.expunge = Mock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        conversation = await long_term_memory.update_conversation_title(
            "conv123", "New Title"
        )

        assert conversation.title == "New Title"
        mock_session.commit.assert_called_once()


    @pytest.mark.asyncio
    async def test_delete_conversation(self, long_term_memory, mock_db_manager):
        """Test deleting a conversation."""
        mock_session = MagicMock()
        mock_conversation = Conversation(id="conv123", user_id="user123")
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_conversation
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.delete = AsyncMock()
        mock_session.commit = AsyncMock()
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        result = await long_term_memory.delete_conversation("conv123")

        assert result is True
        mock_session.delete.assert_called_once_with(mock_conversation)
        mock_session.commit.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_conversation_not_found(
        self, long_term_memory, mock_db_manager
    ):
        """Test deleting non-existent conversation."""
        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        result = await long_term_memory.delete_conversation("conv123")

        assert result is False

    @pytest.mark.asyncio
    async def test_get_conversation_count(self, long_term_memory, mock_db_manager):
        """Test getting conversation count for a user."""
        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.scalar_one.return_value = 5
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_db_manager.get_session.return_value.__aenter__ = AsyncMock(
            return_value=mock_session
        )
        mock_db_manager.get_session.return_value.__aexit__ = AsyncMock()

        count = await long_term_memory.get_conversation_count("user123")

        assert count == 5
