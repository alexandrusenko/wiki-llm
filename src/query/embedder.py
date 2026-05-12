"""Query embedding module for user queries."""

from __future__ import annotations

import numpy as np

from src.embedding import EmbeddingClient


class QueryEmbedder:
    """Embeds user queries using the same embedding model as articles."""

    def __init__(self, embedding_client: EmbeddingClient) -> None:
        """Initialize query embedder with an embedding client.

        Args:
            embedding_client: Client for generating embeddings.
        """
        self._client = embedding_client

    async def embed(self, query: str) -> np.ndarray:
        """Convert user query to embedding vector.

        Uses the same embedding model as article embeddings to ensure
        compatibility when searching the vector store.

        Args:
            query: User query string to embed.

        Returns:
            Numpy array containing the embedding vector.

        Raises:
            ValueError: If query is empty or whitespace.
        """
        if not query or query.isspace():
            raise ValueError("Query cannot be empty")

        return await self._client.embed(query)