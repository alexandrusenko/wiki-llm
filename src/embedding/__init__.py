"""Embedding module for generating text embeddings."""

from src.embedding.client import EmbeddingClient, get_embedding_client

__all__ = ["EmbeddingClient", "get_embedding_client"]