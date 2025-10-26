"""Unit tests for ShortTermMemoryService."""

import asyncio
from unittest.mock import MagicMock, Mock, patch

import pytest

from src.services.short_term_memory import ShortTermMemoryService


class TestShortTermMemoryService:
    """Test suite for ShortTermMemoryService."""

    def test_init_with_valid_database_url(self):
        """Test initialization with valid database URL."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver:
            service = ShortTermMemoryService(
                database_url="postgresql://user:pass@localhost/db",
                memory_size=15,
            )

            assert service.memory_size == 15
            assert service.database_url == "postgresql://user:pass@localhost/db"
            assert service._conn_string == "postgresql://user:pass@localhost/db"
            assert service._enabled is True

    def test_init_without_postgres_saver(self):
        """Test initialization when PostgresSaver is not available."""
        with patch("src.services.short_term_memory.PostgresSaver", None):
            service = ShortTermMemoryService(
                database_url="postgresql://user:pass@localhost/db"
            )

            assert service._enabled is False
            assert service.checkpointer is None

    def test_init_without_database_url(self):
        """Test initialization without database URL."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver:
            service = ShortTermMemoryService(database_url="")

            assert service._enabled is False

    def test_normalize_conn_string_simple(self):
        """Test connection string normalization for simple URLs."""
        url = "postgresql://user:pass@localhost/db"
        normalized = ShortTermMemoryService._normalize_conn_string(url)

        assert normalized == "postgresql://user:pass@localhost/db"

    def test_normalize_conn_string_with_driver(self):
        """Test connection string normalization with driver."""
        url = "postgresql+asyncpg://user:pass@localhost/db"
        normalized = ShortTermMemoryService._normalize_conn_string(url)

        # Should strip the +asyncpg part
        assert normalized == "postgresql://user:pass@localhost/db"

    def test_normalize_conn_string_empty(self):
        """Test connection string normalization with empty string."""
        normalized = ShortTermMemoryService._normalize_conn_string("")
        assert normalized == ""

    def test_normalize_conn_string_complex_driver(self):
        """Test connection string normalization with complex driver."""
        url = "postgresql+psycopg2://user:pass@localhost:5432/db?option=value"
        normalized = ShortTermMemoryService._normalize_conn_string(url)

        assert normalized == "postgresql://user:pass@localhost:5432/db?option=value"

    def test_setup_when_disabled(self):
        """Test setup when service is disabled."""
        with patch("src.services.short_term_memory.PostgresSaver", None):
            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            # Should do nothing
            assert service.checkpointer is None

    def test_setup_success(self):
        """Test successful setup."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            # Mock context manager
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_cm.__exit__ = Mock(return_value=None)
            mock_saver_class.from_conn_string.return_value = mock_cm

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            # Verify checkpointer was setup
            assert service.checkpointer == mock_checkpointer
            mock_checkpointer.setup.assert_called_once()
            mock_saver_class.from_conn_string.assert_called_once_with(
                "postgresql://localhost/db"
            )

    def test_setup_already_setup(self):
        """Test setup when already initialized."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_saver_class.from_conn_string.return_value = mock_cm

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            # Try setup again
            service.setup()

            # Should only be called once
            assert mock_saver_class.from_conn_string.call_count == 1

    def test_setup_failure(self):
        """Test setup with connection failure."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            # Mock failure
            mock_saver_class.from_conn_string.side_effect = Exception("Connection failed")

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            # Service should be disabled after failure
            assert service._enabled is False
            assert service.checkpointer is None

    def test_get_checkpointer_when_enabled(self):
        """Test getting checkpointer when service is enabled."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_saver_class.from_conn_string.return_value = mock_cm

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            checkpointer = service.get_checkpointer()
            assert checkpointer == mock_checkpointer

    def test_get_checkpointer_when_disabled(self):
        """Test getting checkpointer when service is disabled."""
        with patch("src.services.short_term_memory.PostgresSaver", None):
            service = ShortTermMemoryService(database_url="postgresql://localhost/db")

            checkpointer = service.get_checkpointer()
            assert checkpointer is None

    @pytest.mark.asyncio
    async def test_get_recent_messages_when_disabled(self):
        """Test getting recent messages when service is disabled."""
        with patch("src.services.short_term_memory.PostgresSaver", None):
            service = ShortTermMemoryService(database_url="postgresql://localhost/db")

            messages = await service.get_recent_messages("conv123")
            assert messages == []

    @pytest.mark.asyncio
    async def test_get_recent_messages_success(self):
        """Test successfully getting recent messages."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_saver_class.from_conn_string.return_value = mock_cm

            # Mock checkpoint data
            mock_checkpoint = {
                "channel_values": {
                    "conversation_history": [
                        {"role": "user", "content": "msg1"},
                        {"role": "assistant", "content": "msg2"},
                        {"role": "user", "content": "msg3"},
                        {"role": "assistant", "content": "msg4"},
                        {"role": "user", "content": "msg5"},
                    ]
                }
            }

            # Mock checkpointer.get to return checkpoint
            def mock_get(config):
                return mock_checkpoint

            mock_checkpointer.get = mock_get

            service = ShortTermMemoryService(
                database_url="postgresql://localhost/db", memory_size=3
            )
            service.setup()

            messages = await service.get_recent_messages("conv123")

            # Should return only last 3 messages
            assert len(messages) == 3
            assert messages[0]["content"] == "msg3"
            assert messages[1]["content"] == "msg4"
            assert messages[2]["content"] == "msg5"

    @pytest.mark.asyncio
    async def test_get_recent_messages_with_thread_id(self):
        """Test getting messages with custom thread_id."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_saver_class.from_conn_string.return_value = mock_cm

            mock_checkpoint = {
                "channel_values": {"conversation_history": [{"role": "user", "content": "msg1"}]}
            }

            captured_config = None

            def mock_get(config):
                nonlocal captured_config
                captured_config = config
                return mock_checkpoint

            mock_checkpointer.get = mock_get

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            await service.get_recent_messages("conv123", thread_id="custom_thread")

            # Verify custom thread_id was used
            assert captured_config["configurable"]["thread_id"] == "custom_thread"

    @pytest.mark.asyncio
    async def test_get_recent_messages_no_checkpoint(self):
        """Test getting messages when no checkpoint exists."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_saver_class.from_conn_string.return_value = mock_cm

            mock_checkpointer.get = Mock(return_value=None)

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            messages = await service.get_recent_messages("conv123")

            assert messages == []

    @pytest.mark.asyncio
    async def test_get_recent_messages_error(self):
        """Test error handling when retrieving messages."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_saver_class.from_conn_string.return_value = mock_cm

            # Mock error
            mock_checkpointer.get = Mock(side_effect=Exception("Database error"))

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            messages = await service.get_recent_messages("conv123")

            # Should return empty list on error
            assert messages == []

    def test_close_when_disabled(self):
        """Test closing when service is disabled."""
        with patch("src.services.short_term_memory.PostgresSaver", None):
            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.close()

            # Should not raise error
            assert service.checkpointer is None

    def test_close_success(self):
        """Test successful close."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_cm.__exit__ = Mock(return_value=None)
            mock_saver_class.from_conn_string.return_value = mock_cm

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            service.close()

            # Verify context manager was exited
            mock_cm.__exit__.assert_called_once_with(None, None, None)
            assert service.checkpointer is None
            assert service._checkpointer_cm is None

    def test_close_error(self):
        """Test close with error."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver_class:
            mock_cm = MagicMock()
            mock_checkpointer = MagicMock()
            mock_cm.__enter__ = Mock(return_value=mock_checkpointer)
            mock_cm.__exit__ = Mock(side_effect=Exception("Close failed"))
            mock_saver_class.from_conn_string.return_value = mock_cm

            service = ShortTermMemoryService(database_url="postgresql://localhost/db")
            service.setup()

            # Should not raise exception
            service.close()

    def test_memory_size_default(self):
        """Test default memory size."""
        with patch("src.services.short_term_memory.PostgresSaver") as mock_saver:
            service = ShortTermMemoryService(database_url="postgresql://localhost/db")

            assert service.memory_size == 10
