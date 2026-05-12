"""Article search module with vector similarity."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from src.config import get_config
from src.models import Article
from src.query.embedder import QueryEmbedder
from src.storage import ArticleStore
from src.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Search result with ranking info."""
    article: Article
    similarity: float
    rank: int


class ArticleSearcher:
    """Search articles using vector similarity with ranking."""

    def __init__(
        self,
        vector_store: VectorStore,
        article_store: ArticleStore,
        query_embedder: QueryEmbedder,
        top_k: int | None = None,
        threshold: float | None = None
    ) -> None:
        """Initialize article searcher.

        Args:
            vector_store: Vector store for semantic search.
            article_store: Article storage for loading full articles.
            query_embedder: Embedder for converting queries to vectors.
            top_k: Maximum results to return. Defaults to config retrieval.search_top_k.
            threshold: Minimum similarity threshold. Defaults to config retrieval.acceptance_threshold.
        """
        config = get_config()
        self._vector_store = vector_store
        self._article_store = article_store
        self._query_embedder = query_embedder
        self._top_k = top_k if top_k is not None else config.retrieval.search_top_k
        self._threshold = threshold if threshold is not None else config.retrieval.acceptance_threshold

    async def search(self, query: str) -> list[SearchResult]:
        """Search articles by query.

        Args:
            query: User query string to search for.

        Returns:
            List of SearchResult objects ranked by similarity and freshness.

        Raises:
            ValueError: If query is empty or whitespace.
        """
        if not query or query.isspace():
            raise ValueError("Query cannot be empty")

        # Embed query using query embedder
        query_embedding = await self._query_embedder.embed(query)

        # Search vector store for similar articles
        vector_results = await self._vector_store.search(
            query_embedding=query_embedding,
            top_k=self._top_k,
            threshold=self._threshold
        )

        if not vector_results:
            return []

        # Load full articles from article store
        articles: dict[str, Article] = {}
        for result in vector_results:
            article_id = result.get("article_id", "")
            if not article_id:
                continue
            slug = result.get("slug", "")
            if slug:
                article = await self._article_store.load(slug)
                if article:
                    articles[article_id] = article

        # Rank results with alias match boost and freshness
        ranked_results = self._rank_results(vector_results, articles, query)

        return ranked_results

    def _rank_results(
        self,
        results: list[dict],
        articles: dict[str, Article],
        query: str
    ) -> list[SearchResult]:
        """Rank results with alias match boost and freshness.

        Ranking strategy:
        1. Exact alias match gets a boost (add 0.1 to similarity)
        2. Then sort by adjusted similarity descending
        3. Then by freshness (more recent updated_at first)

        Args:
            results: Raw search results from vector store.
            articles: Dictionary mapping article_id to loaded Article objects.
            query: Original search query for alias matching.

        Returns:
            List of SearchResult objects sorted by rank.
        """
        ranked: list[tuple[float, float, SearchResult]] = []

        # Normalize query for matching
        query_lower = query.lower().strip()

        for result in results:
            article_id = result.get("article_id", "")
            article = articles.get(article_id)

            if article is None:
                continue

            # Get base similarity from vector search
            distance = result.get("distance", 1.0)
            similarity = 1.0 - distance

            # Apply alias match boost
            boosted_similarity = similarity

            # Check if query matches any aliases (case-insensitive exact match)
            for alias in article.aliases:
                alias_lower = alias.lower().strip()
                # Check for exact alias match
                if alias_lower == query_lower:
                    boosted_similarity = min(1.0, similarity + 0.1)  # Cap at 1.0
                    break

            # Get freshness score (seconds since last update, inverted)
            # More recent = higher freshness score
            YEAR_SECS = 365 * 24 * 60 * 60
            updated_at = article.metadata.updated_at
            if updated_at:
                current_time = updated_at.timestamp()
                age_seconds = time.time() - current_time
                # Invert: younger = higher score (max 1 year = 0, recent = close to 1)
                freshness = max(0.0, min(1.0, 1.0 - age_seconds / YEAR_SECS))
            else:
                freshness = 0.0

            search_result = SearchResult(
                article=article,
                similarity=boosted_similarity,
                rank=0  # Will be set after sorting
            )

            # Store tuple: (similarity, freshness, result)
            ranked.append((boosted_similarity, freshness, search_result))

        # Sort by similarity descending, then freshness descending, then article_id for determinism
        ranked.sort(key=lambda x: (x[0], x[1], x[2].article.article_id), reverse=True)

        # Assign ranks
        final_results: list[SearchResult] = []
        for rank, (_, _, result) in enumerate(ranked, start=1):
            result.rank = rank
            final_results.append(result)

        return final_results