"""Unit tests for EmbeddingService."""

import hashlib
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import OpenAIError

from src.services.embedding_service import EmbeddingResult, EmbeddingService


class TestEmbeddingService:
    """Test suite for EmbeddingService."""

    @pytest.fixture
    def mock_openai_client(self):
        """Create a mock OpenAI client."""
        client = MagicMock()
        client.embeddings = MagicMock()
        client.embeddings.create = AsyncMock()
        client.close = AsyncMock()
        return client

    @pytest.fixture
    def embedding_service(self, mock_openai_client):
        """Create an embedding service with mocked client."""
        with patch("src.services.embedding_service.AsyncOpenAI") as mock_openai:
            mock_openai.return_value = mock_openai_client
            service = EmbeddingService(
                model="text-embedding-3-small", api_key="test-key", enable_cache=False
            )
            return service

    @pytest.fixture
    def embedding_service_with_cache(self, mock_openai_client):
        """Create an embedding service with caching enabled."""
        with patch("src.services.embedding_service.AsyncOpenAI") as mock_openai:
            mock_openai.return_value = mock_openai_client
            service = EmbeddingService(
                model="text-embedding-3-small", api_key="test-key", enable_cache=True
            )
            return service

    def test_init_requires_api_key(self):
        """Test that initialization requires an API key."""
        # Remove API key from environment if present
        old_key = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with pytest.raises(ValueError, match="OpenAI API key is required"):
                EmbeddingService(model="text-embedding-3-small")
        finally:
            # Restore environment variable
            if old_key is not None:
                os.environ["OPENAI_API_KEY"] = old_key

    def test_init_uses_env_var(self):
        """Test that initialization uses OPENAI_API_KEY from environment."""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}):
            with patch("src.services.embedding_service.AsyncOpenAI") as mock_openai:
                service = EmbeddingService(model="text-embedding-3-small")
                mock_openai.assert_called_once_with(api_key="env-key")
                assert service.model == "text-embedding-3-small"

    def test_cache_key_generation(self, embedding_service):
        """Test cache key generation."""
        text = "test text"
        cache_key = embedding_service._get_cache_key(text)

        # Verify it's a hash
        assert isinstance(cache_key, str)
        assert len(cache_key) == 64  # SHA256 hex digest length

        # Verify consistency
        assert cache_key == embedding_service._get_cache_key(text)

        # Verify different texts have different keys
        different_key = embedding_service._get_cache_key("different text")
        assert cache_key != different_key

    @pytest.mark.asyncio
    async def test_generate_embedding_success(self, embedding_service):
        """Test successful single embedding generation."""
        # Mock API response
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
        embedding_service.client.embeddings.create.return_value = mock_response

        result = await embedding_service.generate_embedding("test text")

        # Verify result
        assert isinstance(result, EmbeddingResult)
        assert result.text == "test text"
        assert result.embedding == [0.1, 0.2, 0.3]
        assert result.model == "text-embedding-3-small"
        assert result.cache_hit is False

        # Verify API call
        embedding_service.client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-small",
            input="test text",
            encoding_format="float",
        )

        # Verify stats
        assert embedding_service.stats["total_requests"] == 1
        assert embedding_service.stats["total_texts_embedded"] == 1
        assert embedding_service.stats["api_calls"] == 1
        assert embedding_service.stats["cache_hits"] == 0

    @pytest.mark.asyncio
    async def test_generate_embedding_with_caching(self, embedding_service_with_cache):
        """Test embedding generation with caching enabled."""
        service = embedding_service_with_cache

        # Mock API response
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=[0.1, 0.2, 0.3])]
        service.client.embeddings.create.return_value = mock_response

        # First call should hit API
        result1 = await service.generate_embedding("test text")
        assert result1.cache_hit is False
        assert service.stats["api_calls"] == 1
        assert service.stats["cache_hits"] == 0

        # Second call should use cache
        result2 = await service.generate_embedding("test text")
        assert result2.cache_hit is True
        assert result2.embedding == [0.1, 0.2, 0.3]
        assert service.stats["api_calls"] == 1  # Still 1
        assert service.stats["cache_hits"] == 1

    @pytest.mark.asyncio
    async def test_generate_embedding_api_error(self, embedding_service):
        """Test handling of API errors during embedding generation."""
        # Mock API error
        embedding_service.client.embeddings.create.side_effect = OpenAIError(
            "API error"
        )

        with pytest.raises(RuntimeError, match="Failed to generate embedding"):
            await embedding_service.generate_embedding("test text")

    @pytest.mark.asyncio
    async def test_generate_embeddings_batch_empty(self, embedding_service):
        """Test batch embedding with empty input."""
        results = await embedding_service.generate_embeddings_batch([])
        assert results == []

    @pytest.mark.asyncio
    async def test_generate_embeddings_batch_success(self, embedding_service):
        """Test successful batch embedding generation."""
        texts = ["text1", "text2", "text3"]

        # Mock API response
        mock_response = MagicMock()
        mock_response.data = [
            MagicMock(embedding=[0.1, 0.2, 0.3]),
            MagicMock(embedding=[0.4, 0.5, 0.6]),
            MagicMock(embedding=[0.7, 0.8, 0.9]),
        ]
        embedding_service.client.embeddings.create.return_value = mock_response

        results = await embedding_service.generate_embeddings_batch(texts)

        # Verify results
        assert len(results) == 3
        for i, result in enumerate(results):
            assert isinstance(result, EmbeddingResult)
            assert result.text == texts[i]
            assert result.cache_hit is False

        # Verify API was called once with all texts
        embedding_service.client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-small",
            input=texts,
            encoding_format="float",
        )

        # Verify stats
        assert embedding_service.stats["total_requests"] == 1
        assert embedding_service.stats["total_texts_embedded"] == 3
        assert embedding_service.stats["api_calls"] == 1

    @pytest.mark.asyncio
    async def test_generate_embeddings_batch_with_caching(
        self, embedding_service_with_cache
    ):
        """Test batch embedding with partial cache hits."""
        service = embedding_service_with_cache
        texts = ["text1", "text2", "text3"]

        # Mock API response for first call
        mock_response1 = MagicMock()
        mock_response1.data = [
            MagicMock(embedding=[0.1, 0.2, 0.3]),
            MagicMock(embedding=[0.4, 0.5, 0.6]),
            MagicMock(embedding=[0.7, 0.8, 0.9]),
        ]
        service.client.embeddings.create.return_value = mock_response1

        # First call should cache all
        results1 = await service.generate_embeddings_batch(texts)
        assert len(results1) == 3
        assert all(not r.cache_hit for r in results1)
        assert service.stats["api_calls"] == 1
        assert service.stats["cache_hits"] == 0

        # Second call with overlapping texts
        mock_response2 = MagicMock()
        mock_response2.data = [MagicMock(embedding=[1.0, 1.1, 1.2])]
        service.client.embeddings.create.return_value = mock_response2

        texts2 = ["text1", "text2", "text4"]  # text4 is new
        results2 = await service.generate_embeddings_batch(texts2)

        assert len(results2) == 3
        assert results2[0].cache_hit is True  # text1 cached
        assert results2[1].cache_hit is True  # text2 cached
        assert results2[2].cache_hit is False  # text4 new
        assert service.stats["api_calls"] == 2  # Only 1 new API call
        assert service.stats["cache_hits"] == 2  # 2 cache hits

    @pytest.mark.asyncio
    async def test_generate_embeddings_batch_with_batching(self, embedding_service):
        """Test that batch embedding respects max_batch_size."""
        # Create service with small batch size
        embedding_service.max_batch_size = 2

        texts = ["text1", "text2", "text3", "text4", "text5"]

        # Mock API responses for multiple batches
        mock_response1 = MagicMock()
        mock_response1.data = [
            MagicMock(embedding=[0.1, 0.2]),
            MagicMock(embedding=[0.3, 0.4]),
        ]

        mock_response2 = MagicMock()
        mock_response2.data = [
            MagicMock(embedding=[0.5, 0.6]),
            MagicMock(embedding=[0.7, 0.8]),
        ]

        mock_response3 = MagicMock()
        mock_response3.data = [MagicMock(embedding=[0.9, 1.0])]

        embedding_service.client.embeddings.create.side_effect = [
            mock_response1,
            mock_response2,
            mock_response3,
        ]

        results = await embedding_service.generate_embeddings_batch(texts)

        # Verify all texts were processed
        assert len(results) == 5
        assert all(isinstance(r, EmbeddingResult) for r in results)

        # Verify API was called 3 times (batches of 2, 2, 1)
        assert embedding_service.client.embeddings.create.call_count == 3
        assert embedding_service.stats["api_calls"] == 3

    @pytest.mark.asyncio
    async def test_generate_embeddings_batch_api_error(self, embedding_service):
        """Test handling of API errors during batch generation."""
        texts = ["text1", "text2"]

        # Mock API error
        embedding_service.client.embeddings.create.side_effect = OpenAIError(
            "API error"
        )

        with pytest.raises(RuntimeError, match="Failed to generate embeddings for batch"):
            await embedding_service.generate_embeddings_batch(texts)

    @pytest.mark.asyncio
    async def test_close(self, embedding_service):
        """Test closing the service."""
        await embedding_service.close()
        embedding_service.client.close.assert_called_once()

    def test_clear_cache(self, embedding_service_with_cache):
        """Test clearing the cache."""
        service = embedding_service_with_cache

        # Add some cache entries
        service._cache["key1"] = [0.1, 0.2]
        service._cache["key2"] = [0.3, 0.4]
        assert len(service._cache) == 2

        # Clear cache
        service.clear_cache()
        assert len(service._cache) == 0

    def test_get_stats_without_cache(self, embedding_service):
        """Test statistics retrieval without cache."""
        # Manually set some stats
        embedding_service.stats["total_requests"] = 10
        embedding_service.stats["total_texts_embedded"] = 20
        embedding_service.stats["api_calls"] = 10
        embedding_service.stats["cache_hits"] = 0

        stats = embedding_service.get_stats()

        assert stats["total_requests"] == 10
        assert stats["total_texts_embedded"] == 20
        assert stats["api_calls"] == 10
        assert stats["cache_hits"] == 0
        assert stats["cache_size"] == 0
        assert stats["cache_hit_rate"] == 0.0
        assert stats["cache_enabled"] is False

    def test_get_stats_with_cache(self, embedding_service_with_cache):
        """Test statistics retrieval with cache."""
        service = embedding_service_with_cache

        # Manually set some stats
        service.stats["total_requests"] = 5
        service.stats["total_texts_embedded"] = 10
        service.stats["api_calls"] = 7
        service.stats["cache_hits"] = 3
        service._cache["key1"] = [0.1, 0.2]
        service._cache["key2"] = [0.3, 0.4]

        stats = service.get_stats()

        assert stats["total_requests"] == 5
        assert stats["total_texts_embedded"] == 10
        assert stats["api_calls"] == 7
        assert stats["cache_hits"] == 3
        assert stats["cache_size"] == 2
        assert stats["cache_hit_rate"] == 0.3  # 3/10
        assert stats["cache_enabled"] is True

    def test_get_stats_zero_embedded(self, embedding_service):
        """Test statistics when no texts have been embedded."""
        stats = embedding_service.get_stats()
        assert stats["cache_hit_rate"] == 0.0
