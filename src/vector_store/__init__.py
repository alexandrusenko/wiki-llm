"""Vector store module for article embeddings using ChromaDB."""

from src.vector_store.chroma_store import VectorStore, get_vector_store

__all__ = ["VectorStore", "get_vector_store"]