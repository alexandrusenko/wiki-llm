"""OpenAI embedding client for text-embedding-3-small."""

from __future__ import annotations

import os

import numpy as np
from openai import AsyncOpenAI

from src.config import get_config


class EmbeddingClient:
    """OpenAI embedding client for generating text embeddings."""

    def __init__(
        self,
        model: str | None = None,
        dimensions: int | None = None,
    ) -> None:
        """Initialize embedding client with optional overrides.

        Args:
            model: Model name. Defaults to config value.
            dimensions: Embedding dimensions. Defaults to config value.
        """
        config = get_config()
        self._model = model or config.embedding.model
        self._dimensions = dimensions or config.embedding.dimensions
        self._client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    async def embed(self, text: str) -> np.ndarray:
        """Generate embedding for text using OpenAI API.

        Args:
            text: Input text to embed.

        Returns:
            Numpy array of embeddings.

        Raises:
            ValueError: If text is empty.
            OpenAIError: If API call fails.
        """
        if not text or text.isspace():
            raise ValueError("Text cannot be empty")

        response = await self._client.embeddings.create(
            model=self._model,
            input=text,
            dimensions=self._dimensions,
        )

        embedding = response.data[0].embedding
        return np.array(embedding, dtype=np.float32)

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of input texts to embed.

        Returns:
            List of numpy arrays of embeddings.

        Raises:
            ValueError: If any text is empty.
            OpenAIError: If API call fails.
        """
        if not texts:
            return []

        for i, text in enumerate(texts):
            if not text or text.isspace():
                raise ValueError(f"Text at index {i} is empty")

        response = await self._client.embeddings.create(
            model=self._model,
            input=texts,
            dimensions=self._dimensions,
        )

        embeddings = [np.array(item.embedding, dtype=np.float32) for item in response.data]
        return embeddings

    @property
    def dimensions(self) -> int:
        """Return embedding dimensions.

        Returns:
            Embedding dimension count.
        """
        return self._dimensions


def get_embedding_client() -> EmbeddingClient:
    """Get embedding client from config.

    Returns:
        EmbeddingClient instance with config-based settings.
    """
    return EmbeddingClient()