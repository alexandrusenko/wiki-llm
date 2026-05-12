"""Context builder for RAG answer generation."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import get_config
from src.query.searcher import SearchResult


@dataclass
class QueryContext:
    """Context for LLM answer generation."""
    article_text: str
    valid_from: str
    sources: list[str]
    history: list[dict]  # Last 2-3 entries
    cross_link_texts: list[str]  # Optional


class ContextBuilder:
    """Builds context from search results for RAG answer generation."""

    def __init__(
        self,
        max_history_entries: int | None = None,
        include_crosslinks: bool | None = None
    ) -> None:
        """Initialize context builder.

        Args:
            max_history_entries: Maximum history entries to include.
                Defaults to config retrieval.max_history_entries.
            include_crosslinks: Whether to include cross-link texts.
                Defaults to config retrieval.include_crosslinks_in_context.
        """
        config = get_config()
        self._max_history_entries = (
            max_history_entries
            if max_history_entries is not None
            else config.retrieval.max_history_entries
        )
        self._include_crosslinks = (
            include_crosslinks
            if include_crosslinks is not None
            else config.retrieval.include_crosslinks_in_context
        )

    def build(
        self,
        search_result: SearchResult,
        include_crosslinks: bool | None = None
    ) -> QueryContext:
        """Build context from search result.

        Args:
            search_result: Search result containing article.
            include_crosslinks: Override for crosslink inclusion.
                Uses instance default if None.

        Returns:
            QueryContext with extracted article data.
        """
        article = search_result.article
        current_state = article.current_state

        # Extract current_state fields
        article_text = current_state.text
        valid_from = current_state.valid_from
        sources = list(current_state.sources)

        # Extract last N history entries as dicts
        history_slice = article.history[-self._max_history_entries:] if self._max_history_entries > 0 else []
        history = [
            {
                "date": entry.date,
                "text": entry.text,
                "supersedes": list(entry.supersedes)
            }
            for entry in history_slice
        ]

        # Optionally include cross-link texts
        should_include_crosslinks = (
            include_crosslinks
            if include_crosslinks is not None
            else self._include_crosslinks
        )

        cross_link_texts: list[str] = []
        if should_include_crosslinks and article.cross_links:
            cross_link_texts = [
                f"{link.title}: {link.reason}"
                for link in article.cross_links
            ]

        return QueryContext(
            article_text=article_text,
            valid_from=valid_from,
            sources=sources,
            history=history,
            cross_link_texts=cross_link_texts
        )

    def build_multi(
        self,
        search_results: list[SearchResult]
    ) -> list[QueryContext]:
        """Build contexts for multiple search results.

        Args:
            search_results: List of search results to process.

        Returns:
            List of QueryContext objects.
        """
        return [self.build(result) for result in search_results]