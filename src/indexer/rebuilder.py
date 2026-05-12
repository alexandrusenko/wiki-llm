"""Index rebuild logic for article search."""

import logging
from typing import Any

from src.storage import ArticleStore
from src.vector_store import VectorStore
from src.embedding import EmbeddingClient

logger = logging.getLogger(__name__)


class IndexRebuilder:
    """Handles rebuilding and updating the article search index."""

    def __init__(
        self,
        article_store: ArticleStore,
        vector_store: VectorStore,
        embedding_client: EmbeddingClient
    ) -> None:
        """Initialize the index rebuilder.

        Args:
            article_store: Storage for articles.
            vector_store: Vector store for embeddings.
            embedding_client: Client for generating embeddings.
        """
        self._article_store = article_store
        self._vector_store = vector_store
        self._embedding_client = embedding_client

    async def rebuild_index(self) -> dict[str, Any]:
        """Rebuild entire article index from storage.

        Loads all articles from ArticleStore, computes embeddings from title
        and current_state.text, adds them to VectorStore with metadata.

        Returns:
            Dictionary with summary: total_articles, indexed, failed.
        """
        articles = await self._article_store.load_all()

        total_articles = len(articles)
        indexed = 0
        failed = 0

        for article in articles:
            try:
                text_to_embed = f"{article.title} {article.current_state.text}"
                embedding = await self._embedding_client.embed(text_to_embed)

                metadata = {
                    "title": article.title,
                    "aliases": article.aliases,
                    "content": article.current_state.text[:500]
                }

                await self._vector_store.add_article(
                    article_id=article.article_id,
                    slug=article.slug,
                    embedding=embedding,
                    metadata=metadata
                )
                indexed += 1
                logger.info("Indexed article: %s (%s)", article.title, article.slug)
            except Exception as exc:
                failed += 1
                logger.error("Failed to index article %s: %s", article.slug, exc)

        return {
            "total_articles": total_articles,
            "indexed": indexed,
            "failed": failed
        }

    async def update_single(self, article_id: str, slug: str) -> None:
        """Update single article in index.

        Loads article from store, computes new embedding, updates in VectorStore.

        Args:
            article_id: Unique identifier for the article.
            slug: URL-friendly slug for the article.
        """
        article = await self._article_store.load(slug)
        if article is None:
            logger.warning("Article not found for update: %s", slug)
            return

        text_to_embed = f"{article.title} {article.current_state.text}"

        try:
            embedding = await self._embedding_client.embed(text_to_embed)
            await self._vector_store.update_article(
                article_id=article_id,
                embedding=embedding,
                metadata={
                    "title": article.title,
                    "aliases": article.aliases,
                    "slug": slug,
                    "content": article.current_state.text[:500]
                }
            )
            logger.info("Updated article in index: %s (%s)", article.title, slug)
        except Exception as exc:
            logger.error("Failed to update index for article %s: %s", slug, exc)
            raise

    async def remove_single(self, article_id: str) -> None:
        """Remove article from index.

        Args:
            article_id: Unique identifier for the article to remove.
        """
        try:
            await self._vector_store.delete_article(article_id)
            logger.info("Removed article from index: %s", article_id)
        except Exception as exc:
            logger.error("Failed to remove from index for article %s: %s", article_id, exc)
            raise