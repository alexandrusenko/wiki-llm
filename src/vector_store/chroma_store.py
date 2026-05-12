"""ChromaDB-based vector store for article embeddings."""

import chromadb
from chromadb.config import Settings
import numpy as np
from pathlib import Path
from typing import Optional

COLLECTION_NAME = "articles"


class VectorStore:
    """ChromaDB-based vector store for article embeddings."""

    def __init__(self, persist_directory: Path):
        """Initialize the vector store with a persist directory.

        Args:
            persist_directory: Directory where ChromaDB data will be persisted.
        """
        self._persist_directory = persist_directory
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection: Optional[chromadb.Collection] = None

    async def initialize(self) -> None:
        """Initialize ChromaDB client with persist directory."""
        self._client = chromadb.PersistentClient(
            path=str(self._persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"description": "Article embeddings for semantic search"}
        )

    async def add_article(
        self,
        article_id: str,
        slug: str,
        embedding: np.ndarray,
        metadata: dict
    ) -> None:
        """Add article embedding to store.

        Args:
            article_id: Unique identifier for the article.
            slug: URL-friendly slug for the article.
            embedding: NumPy array containing the article embedding.
            metadata: Additional metadata for the article.
        """
        if self._collection is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        self._collection.add(
            ids=[article_id],
            embeddings=[embedding.tolist()],
            metadatas=[{**metadata, "slug": slug}],
            documents=[metadata.get("content", "")]
        )

    async def update_article(
        self,
        article_id: str,
        embedding: np.ndarray,
        metadata: dict
    ) -> None:
        """Update existing article embedding.

        Args:
            article_id: Unique identifier for the article.
            embedding: NumPy array containing the updated article embedding.
            metadata: Updated metadata for the article.
        """
        if self._collection is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        slug = metadata.get("slug", "")
        metadata = {**metadata, "slug": slug}
        self._collection.update(
            ids=[article_id],
            embeddings=[embedding.tolist()],
            metadatas=[metadata],
            documents=[metadata.get("content", "")]
        )

    async def delete_article(self, article_id: str) -> None:
        """Delete article from store.

        Args:
            article_id: Unique identifier for the article to delete.
        """
        if self._collection is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        self._collection.delete(ids=[article_id])

    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.7
    ) -> list[dict]:
        """Search for similar articles.

        Args:
            query_embedding: NumPy array containing the query embedding.
            top_k: Maximum number of results to return.
            threshold: Minimum similarity threshold (0-1).

        Returns:
            List of dictionaries containing article_id, slug, distance, and metadata.
        """
        if self._collection is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["metadatas", "distances"]
        )

        search_results = []
        if results["ids"] and results["ids"][0]:
            for i, article_id in enumerate(results["ids"][0]):
                distance = results["distances"][0][i]
                similarity = 1 - distance

                if similarity >= threshold:
                    metadata = results["metadatas"][0][i]
                    search_results.append({
                        "article_id": article_id,
                        "slug": metadata.get("slug", ""),
                        "distance": distance,
                        "metadata": metadata
                    })

        return search_results

    async def get_all_articles(self) -> list[dict]:
        """Get all articles from store.

        Returns:
            List of dictionaries containing article_id, slug, and metadata.
        """
        if self._collection is None:
            raise RuntimeError("VectorStore not initialized. Call initialize() first.")

        all_data = self._collection.get(include=["metadatas"])

        articles = []
        if all_data["ids"]:
            for i, article_id in enumerate(all_data["ids"]):
                articles.append({
                    "article_id": article_id,
                    "metadata": all_data["metadatas"][i]
                })

        return articles

    async def close(self) -> None:
        """Close ChromaDB client."""
        self._client = None
        self._collection = None


# Global vector store instance
_vector_store: Optional[VectorStore] = None


async def get_vector_store(persist_directory: Path) -> VectorStore:
    """Get or create the global vector store instance.

    Args:
        persist_directory: Directory where ChromaDB data will be persisted.

    Returns:
        The VectorStore instance.
    """
    global _vector_store

    if _vector_store is None:
        _vector_store = VectorStore(persist_directory)
        await _vector_store.initialize()

    return _vector_store