"""Tests for the FactProcessorService."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.db.database import DatabaseManager
from src.db.models import UserFact
from src.services.fact_processor import (
    FactProcessingTask,
    FactProcessorService,
)


class TestFactProcessorService:
    """Test suite for FactProcessorService."""

    @pytest.fixture
    def mock_db_manager(self):
        """Create a mock database manager."""
        mock = MagicMock(spec=DatabaseManager)
        mock.get_session = AsyncMock()
        return mock

    @pytest.fixture
    def service(self, mock_db_manager):
        """Create a FactProcessorService with mock database."""
        return FactProcessorService(
            database_manager=mock_db_manager,
            confidence_decay_factor=0.95,
            max_queue_size=10,
        )

    @pytest.mark.asyncio
    async def test_initialization(self):
        """Test service initialization."""
        service = FactProcessorService()
        assert service is not None
        assert service.confidence_decay_factor == 0.95
        assert service.is_running is False
        assert service.processing_queue.maxsize == 100

    @pytest.mark.asyncio
    async def test_start_stop(self, service):
        """Test starting and stopping the service."""
        # Start service
        await service.start()
        assert service.is_running is True
        assert service.worker_task is not None

        # Stop service
        await service.stop()
        assert service.is_running is False

    @pytest.mark.asyncio
    async def test_queue_extraction(self, service):
        """Test queuing extraction tasks."""
        # Queue a task
        result = await service.queue_extraction(
            user_id="user123",
            conversation_id="conv456",
            message="Test message",
            context={"test": "context"},
        )

        assert result is True
        assert service.processing_queue.qsize() == 1

    @pytest.mark.asyncio
    async def test_queue_full(self, service):
        """Test behavior when queue is full."""
        # Fill the queue
        for i in range(10):  # max_queue_size=10
            await service.queue_extraction(
                user_id=f"user{i}",
                conversation_id=f"conv{i}",
                message=f"Message {i}",
                context={},
            )

        # Queue should be full
        assert service.processing_queue.full()

        # Next queue attempt should fail
        result = await service.queue_extraction(
            user_id="overflow",
            conversation_id="overflow",
            message="Overflow message",
            context={},
        )

        assert result is False

    @pytest.mark.asyncio
    async def test_process_task_success(self, service, mock_db_manager):
        """Test successful task processing."""
        # Mock fact extractor response
        with patch.object(service.fact_extractor, "aprocess") as mock_aprocess:
            mock_response = MagicMock()
            mock_response.metadata = {
                "facts": [
                    {
                        "fact_type": "demographics",
                        "fact_key": "age",
                        "fact_value": "25",
                        "confidence_score": 0.9,
                        "reasoning": "Test",
                    }
                ]
            }
            mock_aprocess.return_value = mock_response

            # Mock database session
            mock_session = AsyncMock()
            mock_db_manager.get_session.return_value.__aenter__.return_value = (
                mock_session
            )

            # Create and process task
            task = FactProcessingTask(
                user_id="user123",
                conversation_id="conv456",
                message="I am 25 years old",
                context={},
            )

            await service._process_task(task)

            # Verify extraction was called
            mock_aprocess.assert_called_once()
            assert service.stats["facts_processed"] == 1

    @pytest.mark.asyncio
    async def test_store_new_fact(self, service, mock_db_manager):
        """Test storing a new fact."""
        # Mock database session
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(
            return_value=MagicMock(scalar_one_or_none=lambda: None)
        )
        mock_session.add = MagicMock()
        mock_session.commit = AsyncMock()
        mock_session.flush = AsyncMock()

        # Store fact
        fact_data = {
            "fact_type": "preferences",
            "fact_key": "favorite_color",
            "fact_value": "blue",
            "confidence_score": 0.8,
        }

        await service._store_single_fact(
            mock_session,
            user_id="user123",
            conversation_id="conv456",
            fact_data=fact_data,
        )

        # Verify database operations
        mock_session.add.assert_called()
        mock_session.commit.assert_called()
        assert service.stats["facts_stored"] == 1

    @pytest.mark.asyncio
    async def test_update_existing_fact(self, service, mock_db_manager):
        """Test updating an existing fact."""
        # Create mock existing fact
        existing_fact = UserFact(
            id=1,
            user_id="user123",
            fact_type="demographics",
            fact_key="age",
            fact_value="24",
            confidence_score=0.7,
            last_updated=datetime.now(UTC) - timedelta(days=1),
        )

        # Mock database session
        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none = MagicMock(return_value=existing_fact)
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.add = MagicMock()
        mock_session.commit = AsyncMock()

        # Update fact
        fact_data = {
            "fact_type": "demographics",
            "fact_key": "age",
            "fact_value": "25",
            "confidence_score": 0.9,
        }

        await service._store_single_fact(
            mock_session,
            user_id="user123",
            conversation_id="conv456",
            fact_data=fact_data,
        )

        # Verify update
        assert existing_fact.fact_value == "25"
        mock_session.add.assert_called()  # History should be added
        mock_session.commit.assert_called()
        assert service.stats["facts_updated"] == 1

    @pytest.mark.asyncio
    async def test_apply_global_decay(self, service, mock_db_manager):
        """Test applying global confidence decay."""
        # Create mock facts
        fact1 = UserFact(
            id=1,
            user_id="user1",
            fact_type="demographics",
            fact_key="age",
            fact_value="30",
            confidence_score=0.9,
            last_updated=datetime.now(UTC) - timedelta(days=2),
        )
        fact2 = UserFact(
            id=2,
            user_id="user2",
            fact_type="preferences",
            fact_key="hobby",
            fact_value="reading",
            confidence_score=0.8,
            last_updated=datetime.now(UTC) - timedelta(hours=12),
        )

        # Mock database session
        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars = MagicMock(
            return_value=MagicMock(all=MagicMock(return_value=[fact1, fact2]))
        )
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.add = MagicMock()
        mock_session.commit = AsyncMock()
        mock_db_manager.get_session.return_value.__aenter__.return_value = mock_session

        # Apply decay
        await service.apply_global_decay()

        # Verify decay was applied
        assert fact1.confidence_score < 0.9  # Should be decayed
        assert fact2.confidence_score == 0.8  # Less than 1 day, no decay
        mock_session.commit.assert_called()

    @pytest.mark.asyncio
    async def test_get_user_facts(self, service, mock_db_manager):
        """Test retrieving user facts."""
        # Create mock facts
        facts = [
            UserFact(
                id=1,
                user_id="user123",
                fact_type="demographics",
                fact_key="age",
                fact_value="30",
                confidence_score=0.9,
            ),
            UserFact(
                id=2,
                user_id="user123",
                fact_type="preferences",
                fact_key="hobby",
                fact_value="gaming",
                confidence_score=0.7,
            ),
        ]

        # Mock database session
        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars = MagicMock(
            return_value=MagicMock(all=MagicMock(return_value=facts))
        )
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.expunge = MagicMock()
        mock_db_manager.get_session.return_value.__aenter__.return_value = mock_session

        # Get facts
        result = await service.get_user_facts("user123", min_confidence=0.5)

        # Verify
        assert len(result) == 2
        assert result[0].fact_value == "30"
        assert result[1].fact_value == "gaming"

    @pytest.mark.asyncio
    async def test_get_stats(self, service):
        """Test getting service statistics."""
        # Set some stats
        service.stats["facts_processed"] = 10
        service.stats["facts_stored"] = 5
        service.stats["facts_updated"] = 3
        service.stats["processing_errors"] = 2

        # Get stats
        stats = service.get_stats()

        # Verify
        assert stats["facts_processed"] == 10
        assert stats["facts_stored"] == 5
        assert stats["facts_updated"] == 3
        assert stats["processing_errors"] == 2
        assert "queue_size" in stats
        assert "is_running" in stats

    @pytest.mark.asyncio
    async def test_process_queue_with_error(self, service):
        """Test error handling in queue processing."""
        # Mock fact extractor to raise exception
        with patch.object(service.fact_extractor, "aprocess") as mock_aprocess:
            mock_aprocess.side_effect = Exception("Processing error")

            # Queue and process a task
            await service.queue_extraction(
                user_id="user123",
                conversation_id="conv456",
                message="Test message",
                context={},
            )

            # Process the queue
            task = await service.processing_queue.get()
            await service._process_task(task)

            # Verify error was handled
            assert service.stats["processing_errors"] == 1

    @pytest.mark.asyncio
    async def test_confidence_decay_calculation(self):
        """Test confidence decay calculation."""
        # Create a fact
        fact = UserFact(
            id=1,
            user_id="user1",
            fact_type="demographics",
            fact_key="age",
            fact_value="30",
            confidence_score=1.0,
            last_updated=datetime.now(UTC) - timedelta(days=5),
        )

        # Apply decay
        new_confidence = fact.apply_decay(decay_factor=0.95, days_elapsed=5)

        # Verify decay calculation
        expected = 1.0 * (0.95**5)
        assert abs(new_confidence - expected) < 0.001

    @pytest.mark.asyncio
    async def test_confidence_update(self):
        """Test confidence score update with new observation."""
        # Create a fact
        fact = UserFact(
            id=1,
            user_id="user1",
            fact_type="preferences",
            fact_key="favorite_food",
            fact_value="pizza",
            confidence_score=0.6,
            extraction_count=1,
        )

        # Update confidence with new observation
        new_confidence = fact.update_confidence(
            new_observation_confidence=0.9, weight=0.3
        )

        # Verify update
        expected = (0.7 * 0.6) + (0.3 * 0.9)  # Weighted average
        assert abs(new_confidence - expected) < 0.001
        assert fact.extraction_count == 2

    @pytest.mark.asyncio
    async def test_get_user_facts_with_limit(self, service, mock_db_manager):
        """Test retrieving user facts with a limit."""
        # Create mock facts
        facts = [
            UserFact(
                id=i,
                user_id="user123",
                fact_type="test",
                fact_key=f"fact_{i}",
                fact_value=f"value_{i}",
                confidence_score=0.9 - (i * 0.05),  # Decreasing confidence
            )
            for i in range(20)
        ]

        # Mock database session
        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalars = MagicMock(
            return_value=MagicMock(all=MagicMock(return_value=facts[:10]))  # Only first 10
        )
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.expunge = MagicMock()
        mock_db_manager.get_session.return_value.__aenter__.return_value = mock_session

        # Get facts with limit
        result = await service.get_user_facts("user123", min_confidence=0.3, limit=10)

        # Verify limit was applied
        assert len(result) == 10
        assert result[0].fact_key == "fact_0"
        assert result[9].fact_key == "fact_9"

    @pytest.mark.asyncio
    async def test_process_task_limits_retrieved_facts_for_updater(
        self, service, mock_db_manager
    ):
        """Test that fact processor limits retrieved facts when calling fact updater."""
        # Mock fact extractor response with new fact
        with patch.object(service.fact_extractor, "aprocess") as mock_aprocess:
            mock_response = MagicMock()
            mock_response.metadata = {
                "facts": [
                    {
                        "fact_type": "demographics",
                        "fact_key": "age",
                        "fact_value": "26",
                        "confidence_score": 0.9,
                        "reasoning": "Test",
                    }
                ]
            }
            mock_aprocess.return_value = mock_response

            # Mock get_user_facts to track if limit was passed
            get_user_facts_spy = AsyncMock(return_value=[])
            service.get_user_facts = get_user_facts_spy

            # Mock fact updater
            mock_updater_response = MagicMock()
            mock_updater_response.metadata = {"actions": []}
            service.fact_updater = MagicMock()
            service.fact_updater.aprocess = AsyncMock(return_value=mock_updater_response)

            # Mock database session
            mock_session = AsyncMock()
            mock_db_manager.get_session.return_value.__aenter__.return_value = (
                mock_session
            )

            # Create and process task
            task = FactProcessingTask(
                user_id="user123",
                conversation_id="conv456",
                message="I am 26 years old",
                context={},
            )

            await service._process_task(task)

            # Verify get_user_facts was called with limit parameter
            get_user_facts_spy.assert_awaited_once()
            call_args = get_user_facts_spy.call_args
            assert call_args[1]["limit"] == 20, "Expected limit of 20 for updater"
