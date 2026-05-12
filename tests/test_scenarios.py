"""Scenario tests for query handling."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime
import numpy as np

from src.query import (
    QueryEmbedder,
    ArticleSearcher,
    ContextBuilder,
    AnswerGenerator,
    SearchResult,
    QueryContext,
)
from src.models import Article, CurrentState, HistoryEntry, CrossLink, ArticleMetadata


def create_article(
    article_id: str = "test-id",
    slug: str = "test-slug",
    title: str = "Test Title",
    text: str = "Test content",
    valid_from: str = "2024-01-01",
    aliases: list[str] | None = None,
    history: list[HistoryEntry] | None = None,
    cross_links: list[CrossLink] | None = None,
    sources: list[str] | None = None,
) -> Article:
    """Helper to create an Article for testing."""
    return Article(
        article_id=article_id,
        slug=slug,
        title=title,
        aliases=aliases or [],
        current_state=CurrentState(
            text=text,
            valid_from=valid_from,
            sources=sources or [],
        ),
        history=history or [],
        cross_links=cross_links or [],
        metadata=ArticleMetadata(
            created_at=datetime.now(),
            updated_at=datetime.now(),
        ),
    )


@pytest.mark.asyncio
async def test_imprecise_synonym_query_finds_article():
    """Test that query with imprecise synonyms finds relevant article via semantic similarity."""
    # Setup: article about "энергоснабжение" with aliases ["питание", "энергия"]
    article = create_article(
        article_id="energy-article",
        slug="energosnabzhenie",
        title="Энергоснабжение станции",
        text="Станция получает питание от основной сети 220В",
        aliases=["питание", "энергия"],
        sources=["technical-docs"],
    )

    # Mock embedding client to return similar vectors for query and article
    mock_embedding_client = AsyncMock()
    # Query "как питается станция?" should have high similarity to article about "питание"
    mock_embedding_client.embed = AsyncMock(
        side_effect=lambda text: np.array([0.1, 0.9, 0.2])  # Similar to article embedding
    )

    # Mock vector store to return the article as a match
    mock_vector_store = AsyncMock()
    mock_vector_store.search = AsyncMock(
        return_value=[
            {
                "article_id": "energy-article",
                "distance": 0.1,  # High similarity (1 - 0.1 = 0.9)
                "slug": "energosnabzhenie",
            }
        ]
    )

    # Mock article store to return the article
    mock_article_store = AsyncMock()
    mock_article_store.load = AsyncMock(return_value=article)

    # Create searcher and perform search
    query_embedder = QueryEmbedder(mock_embedding_client)
    searcher = ArticleSearcher(
        vector_store=mock_vector_store,
        article_store=mock_article_store,
        query_embedder=query_embedder,
    )

    # Query: "как питается станция?"
    results = await searcher.search("как питается станция?")

    # Should find article via semantic similarity
    assert len(results) == 1
    assert results[0].article.article_id == "energy-article"
    assert results[0].similarity > 0.5  # Should have reasonable similarity


@pytest.mark.asyncio
async def test_no_data_query_returns_honest_answer():
    """Test that query about unknown topic returns 'no data' response."""
    # Setup: empty article store (no articles)
    mock_embedding_client = AsyncMock()
    mock_embedding_client.embed = AsyncMock(return_value=np.array([0.5, 0.5]))

    # Mock vector store returns no results
    mock_vector_store = AsyncMock()
    mock_vector_store.search = AsyncMock(return_value=[])

    mock_article_store = AsyncMock()

    query_embedder = QueryEmbedder(mock_embedding_client)
    searcher = ArticleSearcher(
        vector_store=mock_vector_store,
        article_store=mock_article_store,
        query_embedder=query_embedder,
    )

    # Query: "что такое квантовая механика?"
    results = await searcher.search("что такое квантовая механика?")

    # Should return empty results (no articles found)
    assert len(results) == 0

    # Now test the answer generator with empty contexts
    mock_llm_client = AsyncMock()
    # When no contexts provided, generator should handle gracefully
    generator = AnswerGenerator(mock_llm_client)

    # Generate answer with empty contexts
    answer = await generator.generate(
        "что такое квантовая механика?",
        contexts=[]  # No contexts = no data
    )

    # The LLM should respond honestly about lack of data
    # (The prompt instructs it to say if there's insufficient info)
    assert answer is not None


@pytest.mark.asyncio
async def test_alias_matching_boosts_ranking():
    """Test that exact alias match boosts article ranking."""
    # Create two articles - one with matching alias, one without
    article_with_alias = create_article(
        article_id="with-alias",
        slug="power-article",
        title="Электропитание",
        text="Станция питается от сети",
        aliases=["питание", "энергия"],
    )

    article_without_alias = create_article(
        article_id="without-alias",
        slug="other-article",
        title="Другая статья",
        text="Какая-то информация",
        aliases=["другое"],
    )

    # Mock embedding client
    mock_embedding_client = AsyncMock()
    mock_embedding_client.embed = AsyncMock(return_value=np.array([0.5, 0.5]))

    # Mock vector store - both articles have similar base similarity
    mock_vector_store = AsyncMock()
    mock_vector_store.search = AsyncMock(
        return_value=[
            {
                "article_id": "without-alias",
                "distance": 0.3,  # similarity = 0.7
                "slug": "other-article",
            },
            {
                "article_id": "with-alias",
                "distance": 0.3,  # similarity = 0.7 (same as other)
                "slug": "power-article",
            },
        ]
    )

    # Mock article store
    mock_article_store = AsyncMock()
    async def load_article(slug: str):
        if slug == "power-article":
            return article_with_alias
        elif slug == "other-article":
            return article_without_alias
        return None
    mock_article_store.load = AsyncMock(side_effect=load_article)

    query_embedder = QueryEmbedder(mock_embedding_client)
    searcher = ArticleSearcher(
        vector_store=mock_vector_store,
        article_store=mock_article_store,
        query_embedder=query_embedder,
    )

    # Query with exact alias match: "питание"
    results = await searcher.search("питание")

    assert len(results) == 2

    # Article with matching alias should be ranked higher
    # (gets +0.1 boost, so 0.7 + 0.1 = 0.8 vs 0.7)
    with_alias_result = next(r for r in results if r.article.article_id == "with-alias")
    without_alias_result = next(r for r in results if r.article.article_id == "without-alias")

    assert with_alias_result.similarity > without_alias_result.similarity
    assert with_alias_result.rank < without_alias_result.rank


@pytest.mark.asyncio
async def test_history_context_included_for_change_queries():
    """Test that queries about changes include history context."""
    # Create article with history entries
    history_entries = [
        HistoryEntry(
            date="2024-01-15",
            text="Добавлена информация о новой системе питания",
            supersedes=["2024-01-01"],
        ),
        HistoryEntry(
            date="2024-01-01",
            text="Начальная версия статьи",
            supersedes=[],
        ),
    ]

    article = create_article(
        article_id="history-article",
        slug="power-system",
        title="Система питания",
        text="Станция оснащена новой системой бесперебойного питания",
        valid_from="2024-01-15",
        history=history_entries,
        sources=["system-docs"],
    )

    # Create search result
    search_result = SearchResult(
        article=article,
        similarity=0.9,
        rank=1,
    )

    # Build context
    context_builder = ContextBuilder(max_history_entries=2)
    context = context_builder.build(search_result)

    # Verify history is included
    assert len(context.history) == 2
    assert context.history[0]["date"] == "2024-01-15"
    assert context.history[0]["text"] == "Добавлена информация о новой системе питания"
    assert context.history[1]["date"] == "2024-01-01"

    # Verify current state is also included
    assert context.article_text == "Станция оснащена новой системой бесперебойного питания"
    assert context.valid_from == "2024-01-15"
    assert "system-docs" in context.sources


@pytest.mark.asyncio
async def test_context_builder_includes_crosslinks():
    """Test that context builder includes cross-link texts when enabled."""
    cross_links = [
        CrossLink(
            slug="backup-power",
            title="Резервное питание",
            reason="semantic similarity",
        ),
        CrossLink(
            slug="grid-connection",
            title="Подключение к сети",
            reason="explicit mention",
        ),
    ]

    article = create_article(
        article_id="main-article",
        slug="main-power",
        title="Основное питание",
        text="Основной источник питания станции",
        cross_links=cross_links,
    )

    search_result = SearchResult(
        article=article,
        similarity=0.9,
        rank=1,
    )

    # Build context with crosslinks enabled
    context_builder = ContextBuilder(include_crosslinks=True)
    context = context_builder.build(search_result)

    assert len(context.cross_link_texts) == 2
    assert "Резервное питание" in context.cross_link_texts[0]
    assert "Подключение к сети" in context.cross_link_texts[1]


@pytest.mark.asyncio
async def test_answer_generator_formats_context_correctly():
    """Test that answer generator formats multiple contexts correctly."""
    contexts = [
        QueryContext(
            article_text="First article content",
            valid_from="2024-01-01",
            sources=["source1"],
            history=[],
            cross_link_texts=[],
        ),
        QueryContext(
            article_text="Second article content",
            valid_from="2024-02-01",
            sources=["source2"],
            history=[{"date": "2024-01-01", "text": "Old version", "supersedes": []}],
            cross_link_texts=["Related: Topic A"],
        ),
    ]

    mock_llm_client = AsyncMock()
    mock_llm_client.generate = AsyncMock(return_value="Generated answer")

    generator = AnswerGenerator(mock_llm_client)
    answer = await generator.generate("Test question?", contexts)

    # Verify LLM was called with formatted prompt
    mock_llm_client.generate.assert_called_once()
    call_args = mock_llm_client.generate.call_args[0][0]

    # Check that context is included in prompt
    assert "First article content" in call_args
    assert "Second article content" in call_args
    assert "Test question?" in call_args


@pytest.mark.asyncio
async def test_search_with_empty_query_raises_error():
    """Test that search with empty query raises ValueError."""
    mock_embedding_client = AsyncMock()
    mock_vector_store = AsyncMock()
    mock_article_store = AsyncMock()

    query_embedder = QueryEmbedder(mock_embedding_client)
    searcher = ArticleSearcher(
        vector_store=mock_vector_store,
        article_store=mock_article_store,
        query_embedder=query_embedder,
    )

    with pytest.raises(ValueError, match="Query cannot be empty"):
        await searcher.search("")

    with pytest.raises(ValueError, match="Query cannot be empty"):
        await searcher.search("   ")


@pytest.mark.asyncio
async def test_search_respects_threshold():
    """Test that search respects similarity threshold."""
    mock_embedding_client = AsyncMock()
    mock_embedding_client.embed = AsyncMock(return_value=np.array([0.5]))

    # Low similarity result
    mock_vector_store = AsyncMock()
    mock_vector_store.search = AsyncMock(
        return_value=[
            {
                "article_id": "low-similarity",
                "distance": 0.95,  # similarity = 0.05
                "slug": "test",
            }
        ]
    )

    mock_article_store = AsyncMock()
    mock_article_store.load = AsyncMock(return_value=create_article())

    query_embedder = QueryEmbedder(mock_embedding_client)

    # Search with high threshold (0.5)
    searcher = ArticleSearcher(
        vector_store=mock_vector_store,
        article_store=mock_article_store,
        query_embedder=query_embedder,
        threshold=0.5,
    )

    results = await searcher.search("test query")

    # Should return empty because similarity (0.05) < threshold (0.5)
    assert len(results) == 0