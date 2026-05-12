"""Cross-link augmenter for semantic similarity."""

from __future__ import annotations

import numpy as np

from src.config import get_config
from src.embedding import EmbeddingClient
from src.models import Article, CrossLink
from src.vector_store import VectorStore


class CrossLinkAugmenter:
    """Augmenter that adds semantic similarity cross-links to articles."""

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_client: EmbeddingClient,
        top_k: int | None = None,
        link_similarity_threshold: float | None = None,
    ) -> None:
        """Initialize the cross-link augmenter.

        Args:
            vector_store: Vector store for similarity search.
            embedding_client: Client for generating embeddings.
            top_k: Maximum number of similar articles to link. Defaults to config.
            link_similarity_threshold: Minimum similarity threshold (0-1). Defaults to config.
        """
        self._vector_store = vector_store
        self._embedding_client = embedding_client

        config = get_config()
        self._top_k = top_k if top_k is not None else config.cross_links.top_k
        self._threshold = (
            link_similarity_threshold
            if link_similarity_threshold is not None
            else config.cross_links.link_similarity_threshold
        )

    async def augment(self, article: Article) -> Article:
        """Add semantic similarity cross-links to article.

        Args:
            article: The article to augment with cross-links.

        Returns:
            The article with new cross-links added.
        """
        embedding = await self._compute_article_embedding(article)

        search_results = await self._vector_store.search(
            query_embedding=embedding,
            top_k=self._top_k,
            threshold=self._threshold,
        )

        existing_slugs = {link.slug for link in article.cross_links}

        for result in search_results:
            if result["article_id"] == article.article_id:
                continue

            slug = result["slug"]
            if slug in existing_slugs:
                continue

            title = result["metadata"].get("title", slug)
            link = CrossLink(
                slug=slug,
                title=title,
                reason="semantic similarity",
            )
            article.cross_links.append(link)
            existing_slugs.add(slug)

        return article

    async def _compute_article_embedding(self, article: Article) -> np.ndarray:
        """Compute embedding for article from title and current state text.

        Args:
            article: The article to embed.

        Returns:
            NumPy array containing the article embedding.
        """
        text = f"{article.title} {article.current_state.text}"
        return await self._embedding_client.embed(text)
