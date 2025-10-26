"""Service for generating text embeddings for semantic search."""

import asyncio
import hashlib
import os
from typing import Any

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

try:  # pragma: no cover - optional dependency
    from langsmith.run_helpers import traceable  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    # Fallback decorator if langsmith not available
    def traceable(name=None, run_type=None):  # type: ignore
        def decorator(func):  # type: ignore
            return func

        return decorator


class EmbeddingResult(BaseModel):
    """Result of embedding generation."""

    text: str = Field(description="Original text")
    embedding: list[float] = Field(description="Embedding vector")
    model: str = Field(description="Model used for embedding")
    cache_hit: bool = Field(default=False, description="Whether result was cached")


class EmbeddingService:
    """
    Service for generating embeddings using OpenAI's embedding models.

    Supports batch processing and optional caching to reduce API costs.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        enable_cache: bool = False,
        max_batch_size: int = 100,
    ):
        """
        Initialize the embedding service.

        Args:
            model: OpenAI embedding model to use
            api_key: OpenAI API key (uses OPENAI_API_KEY env var if not provided)
            enable_cache: Whether to enable in-memory caching
            max_batch_size: Maximum number of texts to embed in a single API call
        """
        self.model = model
        self.max_batch_size = max_batch_size
        self.enable_cache = enable_cache

        # Initialize OpenAI client
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenAI API key is required. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )

        self.client = AsyncOpenAI(api_key=api_key)

        # Simple in-memory cache (text_hash -> embedding)
        self._cache: dict[str, list[float]] = {}

        # Statistics
        self.stats = {
            "total_requests": 0,
            "total_texts_embedded": 0,
            "cache_hits": 0,
            "api_calls": 0,
        }

    def _get_cache_key(self, text: str) -> str:
        """
        Generate cache key for text.

        Args:
            text: Text to generate key for

        Returns:
            Cache key (hash of text + model)
        """
        content = f"{self.model}:{text}"
        return hashlib.sha256(content.encode()).hexdigest()

    @traceable(name="embedding_service_generate", run_type="embedding")
    async def generate_embedding(self, text: str) -> EmbeddingResult:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            EmbeddingResult with embedding vector
        """
        self.stats["total_requests"] += 1
        self.stats["total_texts_embedded"] += 1

        # Check cache if enabled
        cache_hit = False
        if self.enable_cache:
            cache_key = self._get_cache_key(text)
            if cache_key in self._cache:
                self.stats["cache_hits"] += 1
                return EmbeddingResult(
                    text=text,
                    embedding=self._cache[cache_key],
                    model=self.model,
                    cache_hit=True,
                )

        # Generate embedding via API
        try:
            response = await self.client.embeddings.create(
                model=self.model,
                input=text,
                encoding_format="float",
            )

            embedding = response.data[0].embedding
            self.stats["api_calls"] += 1

            # Cache result if enabled
            if self.enable_cache:
                cache_key = self._get_cache_key(text)
                self._cache[cache_key] = embedding

            return EmbeddingResult(
                text=text,
                embedding=embedding,
                model=self.model,
                cache_hit=cache_hit,
            )

        except Exception as e:
            raise RuntimeError(f"Failed to generate embedding: {e}") from e

    @traceable(name="embedding_service_batch", run_type="embedding")
    async def generate_embeddings_batch(
        self, texts: list[str]
    ) -> list[EmbeddingResult]:
        """
        Generate embeddings for multiple texts efficiently.

        Handles batching automatically to respect API limits.

        Args:
            texts: List of texts to embed

        Returns:
            List of EmbeddingResults
        """
        if not texts:
            return []

        self.stats["total_requests"] += 1
        self.stats["total_texts_embedded"] += len(texts)

        results: list[EmbeddingResult] = []

        # Check cache for all texts first
        uncached_texts: list[tuple[int, str]] = []  # (original_index, text)
        cached_results: dict[int, EmbeddingResult] = {}

        if self.enable_cache:
            for i, text in enumerate(texts):
                cache_key = self._get_cache_key(text)
                if cache_key in self._cache:
                    self.stats["cache_hits"] += 1
                    cached_results[i] = EmbeddingResult(
                        text=text,
                        embedding=self._cache[cache_key],
                        model=self.model,
                        cache_hit=True,
                    )
                else:
                    uncached_texts.append((i, text))
        else:
            uncached_texts = list(enumerate(texts))

        # Process uncached texts in batches
        uncached_results: dict[int, EmbeddingResult] = {}
        if uncached_texts:
            for batch_start in range(0, len(uncached_texts), self.max_batch_size):
                batch_end = min(batch_start + self.max_batch_size, len(uncached_texts))
                batch = uncached_texts[batch_start:batch_end]

                # Extract just the texts for API call
                batch_texts = [text for _, text in batch]
                batch_indices = [idx for idx, _ in batch]

                try:
                    response = await self.client.embeddings.create(
                        model=self.model,
                        input=batch_texts,
                        encoding_format="float",
                    )

                    self.stats["api_calls"] += 1

                    # Process results
                    for i, (original_idx, text) in enumerate(batch):
                        embedding = response.data[i].embedding

                        # Cache result if enabled
                        if self.enable_cache:
                            cache_key = self._get_cache_key(text)
                            self._cache[cache_key] = embedding

                        uncached_results[original_idx] = EmbeddingResult(
                            text=text,
                            embedding=embedding,
                            model=self.model,
                            cache_hit=False,
                        )

                except Exception as e:
                    raise RuntimeError(
                        f"Failed to generate embeddings for batch: {e}"
                    ) from e

        # Combine cached and uncached results in original order
        results = []
        for i in range(len(texts)):
            if i in cached_results:
                results.append(cached_results[i])
            elif i in uncached_results:
                results.append(uncached_results[i])
            else:
                raise RuntimeError(f"Missing result for index {i}")

        return results

    async def close(self):
        """Close the OpenAI client."""
        await self.client.close()

    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()

    def get_stats(self) -> dict[str, Any]:
        """
        Get service statistics.

        Returns:
            Dictionary of statistics
        """
        cache_hit_rate = 0.0
        if self.stats["total_texts_embedded"] > 0:
            cache_hit_rate = (
                self.stats["cache_hits"] / self.stats["total_texts_embedded"]
            )

        return {
            **self.stats,
            "cache_size": len(self._cache),
            "cache_hit_rate": cache_hit_rate,
            "cache_enabled": self.enable_cache,
        }
