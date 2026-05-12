"""Integration tests for full pipeline: ingest -> parse -> chunk -> extract -> cluster -> article."""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.chunker import Chunker, Chunk
from src.clustering import Clusterer, ClusterResult
from src.editor import ArticleEditor
from src.extractor import FactExtractor
from src.llm import LLMClient
from src.models import Article, Concept, ConceptSource, CurrentState, HistoryEntry, CrossLink, ArticleMetadata
from src.models.article import ArticleMetadata
from src.parser import parse_file
from src.storage import ArticleStore
from src.vector_store import VectorStore


# =============================================================================
# Test Fixtures
# =============================================================================

@pytest.fixture
def mock_llm_client():
    """Mock LLM client for testing."""
    client = MagicMock(spec=LLMClient)
    client.generate = AsyncMock(return_value=json.dumps({"title": "Test", "slug": "test"}))
    client.generate_json = AsyncMock(return_value=[
        {
            "type": "decision",
            "content": "Решено использовать термоэлектричество",
            "entities": ["термоэлектричество"],
            "supersedes_entity": [],
        }
    ])
    return client


@pytest.fixture
def mock_embedding_client():
    """Mock embedding client for testing."""
    client = MagicMock()
    client.embed = AsyncMock(return_value=[0.1, 0.2, 0.3])
    client.embed_batch = AsyncMock(return_value=[[0.1, 0.2, 0.3]])
    return client


@pytest.fixture
def mock_vector_store():
    """Mock vector store for testing."""
    client = MagicMock(spec=VectorStore)
    client.search = AsyncMock(return_value=[])  # Empty results = new article
    return client


@pytest.fixture
def article_store(tmp_path):
    """Create ArticleStore with temp directory."""
    articles_dir = tmp_path / "articles"
    articles_dir.mkdir()
    store = ArticleStore(articles_dir)
    return store


@pytest.fixture
def chunker(mock_config):
    """Create Chunker with default settings."""
    return Chunker(window_size=100, overlap=20)


@pytest.fixture
def sample_message(mock_config):
    """Sample parsed message for testing."""
    from src.parser.base import Message
    return Message(
        message_id="msg001",
        date="2025-04-07",
        author="Иван",
        subject="Термоэлектричество",
        body="Решено использовать термоэлектричество для питания станции.",
    )


@pytest.fixture
def sample_chunk(sample_message, mock_config):
    """Sample chunk for testing."""
    return Chunk(
        text="Решено использовать термоэлектричество для питания станции.",
        source_message_id=sample_message.message_id,
        chunk_id=f"{sample_message.message_id}_chunk_0",
        metadata={
            "date": sample_message.date,
            "author": sample_message.author,
            "subject": sample_message.subject,
            "chunk_index": 0,
        },
    )


@pytest.fixture
def sample_concepts(sample_message):
    """Sample extracted concepts for testing."""
    return [
        Concept(
            concept_id="concept001",
            type="decision",
            content="Решено использовать термоэлектричество для питания станции",
            entities=["термоэлектричество", "станция"],
            supersedes_entity=[],
            source=ConceptSource(
                message_id=sample_message.message_id,
                date=sample_message.date,
                author=sample_message.author,
                chunk_id=f"{sample_message.message_id}_chunk_0",
            ),
        ),
    ]


@pytest.fixture
def sample_article():
    """Sample article for testing updates."""
    now = datetime.utcnow()
    return Article(
        article_id="article-001",
        slug="termoelektrichestvo",
        title="Термоэлектричество",
        aliases=["термо-ТЭГ"],
        current_state=CurrentState(
            text="Решено использовать термоэлектричество для питания станции",
            valid_from="2025-04-07",
            sources=["msg001"],
        ),
        history=[],
        cross_links=[],
        metadata=ArticleMetadata(
            created_at=now,
            updated_at=now,
            embedding=[0.1, 0.2, 0.3],
        ),
    )


# =============================================================================
# Integration Tests - Pipeline Chain
# =============================================================================

class TestFullIngestToArticle:
    """Test full chain: file -> vault -> parse -> chunk -> extract -> cluster -> article."""

    @pytest.mark.asyncio
    async def test_parse_file_returns_messages(self, tmp_path, mock_config):
        """Test that parse_file correctly parses a text file."""
        # Create test file
        test_file = tmp_path / "test.txt"
        test_file.write_text(
            "Дата: 2025-04-07\n"
            "Автор: Иван\n"
            "Тема: Решение\n\n"
            "Решено использовать термоэлектричество для питания станции."
        )

        messages = parse_file(test_file)

        assert len(messages) == 1
        assert messages[0].date == "2025-04-07"
        assert messages[0].author == "Иван"
        assert "термоэлектричество" in messages[0].body

    @pytest.mark.asyncio
    async def test_chunker_splits_message_into_chunks(self, sample_message, chunker):
        """Test that Chunker splits message into chunks with overlap."""
        chunks = chunker.chunk_message(sample_message)

        assert len(chunks) >= 1
        assert all(isinstance(c, Chunk) for c in chunks)
        assert all(c.source_message_id == sample_message.message_id for c in chunks)
        assert all(c.chunk_id.startswith(sample_message.message_id) for c in chunks)

    @pytest.mark.asyncio
    async def test_extractor_extracts_concepts_from_chunk(self, mock_llm_client, sample_chunk):
        """Test that FactExtractor extracts concepts from a chunk."""
        extractor = FactExtractor(mock_llm_client)

        concepts = await extractor.extract(sample_chunk)

        assert len(concepts) >= 1
        assert concepts[0].type == "decision"
        assert "термоэлектричество" in concepts[0].content
        mock_llm_client.generate_json.assert_called_once()

    @pytest.mark.asyncio
    async def test_extractor_batch_extracts_concepts(self, mock_llm_client, sample_message, mock_config):
        """Test that FactExtractor extracts concepts from multiple chunks."""
        # Create multiple chunks
        chunks = [
            Chunk(
                text="Первое утверждение о системе.",
                source_message_id=sample_message.message_id,
                chunk_id=f"{sample_message.message_id}_chunk_0",
                metadata={
                    "date": sample_message.date,
                    "author": sample_message.author,
                    "subject": sample_message.subject,
                    "chunk_index": 0,
                },
            ),
            Chunk(
                text="Второе утверждение о системе.",
                source_message_id=sample_message.message_id,
                chunk_id=f"{sample_message.message_id}_chunk_1",
                metadata={
                    "date": sample_message.date,
                    "author": sample_message.author,
                    "subject": sample_message.subject,
                    "chunk_index": 1,
                },
            ),
        ]

        extractor = FactExtractor(mock_llm_client)
        all_concepts = await extractor.extract_batch(chunks)

        assert len(all_concepts) >= 2

    @pytest.mark.asyncio
    async def test_clusterer_creates_new_cluster(self, mock_vector_store, mock_embedding_client, sample_concepts):
        """Test that Clusterer creates new cluster for unmatched concepts."""
        clusterer = Clusterer(
            vector_store=mock_vector_store,
            embedding_client=mock_embedding_client,
            similarity_threshold=0.7,
            min_concepts_for_article=1,
        )

        results = await clusterer.cluster_batch(sample_concepts)

        assert len(results) == 1
        assert results[0].is_new_article is True
        assert results[0].article_id is None

    @pytest.mark.asyncio
    async def test_clusterer_binds_to_existing_article(self, mock_vector_store, mock_embedding_client, sample_concepts):
        """Test that Clusterer binds concept to existing article when similar."""
        mock_vector_store.search = AsyncMock(return_value=[
            {"article_id": "existing-001", "title": "Existing Article"}
        ])

        clusterer = Clusterer(
            vector_store=mock_vector_store,
            embedding_client=mock_embedding_client,
            similarity_threshold=0.7,
            min_concepts_for_article=1,
        )

        results = await clusterer.cluster_batch(sample_concepts)

        assert len(results) == 1
        assert results[0].is_new_article is False
        assert results[0].article_id == "existing-001"

    @pytest.mark.asyncio
    async def test_clusterer_finalize_clusters(self, mock_vector_store, mock_embedding_client, sample_concepts):
        """Test that Clusterer.finalize_clusters groups concepts correctly."""
        clusterer = Clusterer(
            vector_store=mock_vector_store,
            embedding_client=mock_embedding_client,
            similarity_threshold=0.7,
            min_concepts_for_article=1,
        )

        batch_results = await clusterer.cluster_batch(sample_concepts)
        finalized = clusterer.finalize_clusters(batch_results)

        assert len(finalized) == 1
        assert finalized[0].is_new_article is True

    @pytest.mark.asyncio
    async def test_article_editor_creates_new_article(self, mock_llm_client, sample_concepts):
        """Test that ArticleEditor creates new article from concepts."""
        mock_llm_client.generate = AsyncMock(return_value=json.dumps({
            "title": "Термоэлектричество",
            "slug": "termoelektrichestvo",
        }))

        editor = ArticleEditor(mock_llm_client)

        article = await editor.create_new(sample_concepts)

        assert article.title == "Термоэлектричество"
        assert article.slug == "termoelektrichestvo"
        assert article.current_state.text == sample_concepts[0].content
        assert article.current_state.valid_from == sample_concepts[0].source.date

    @pytest.mark.asyncio
    async def test_article_store_saves_and_loads_article(self, article_store):
        """Test that ArticleStore correctly saves and loads articles."""
        article = Article(
            slug="test_article",
            title="Test Article",
            current_state=CurrentState(
                text="Initial state",
                valid_from="2025-04-07",
                sources=["msg001"],
            ),
            history=[],
            cross_links=[],
            metadata=ArticleMetadata(
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            ),
        )

        await article_store.save(article)

        loaded = await article_store.load("test_article")
        assert loaded is not None
        assert loaded.slug == "test_article"
        assert loaded.title == "Test Article"
        assert loaded.current_state.text == "Initial state"


# =============================================================================
# Integration Tests - Article Update with History
# =============================================================================

class TestArticleUpdateHistory:
    """Test that article updates preserve history."""

    @pytest.mark.asyncio
    async def test_article_update_creates_history(self, mock_llm_client, sample_article):
        """Test that updating an article creates a history entry."""
        mock_llm_client.generate = AsyncMock(return_value=json.dumps({
            "current_state": {
                "text": "Термоэлектричество используется для питания станции с дополнительной изоляцией",
                "valid_from": "2025-04-08",
                "sources": ["msg001", "msg002"],
            },
            "history": [
                {
                    "date": "2025-04-07",
                    "text": "Решено использовать термоэлектричество для питания станции",
                    "supersedes": [],
                }
            ],
            "cross_links": [],
        }))

        editor = ArticleEditor(mock_llm_client)

        new_concepts = [
            Concept(
                concept_id="concept002",
                type="requirement",
                content="Нужна дополнительная изоляция для генератора",
                entities=["изоляция", "генератор"],
                supersedes_entity=[],
                source=ConceptSource(
                    message_id="msg002",
                    date="2025-04-08",
                    author="Петр",
                    chunk_id="chunk002",
                ),
            ),
        ]

        updated_article = await editor.update_article(sample_article, new_concepts)

        assert len(updated_article.history) == 1
        assert updated_article.history[0].date == "2025-04-07"
        assert "термоэлектричество" in updated_article.history[0].text

    @pytest.mark.asyncio
    async def test_canceling_decision_updates_history(self, mock_llm_client, sample_article):
        """Test that a canceling decision creates history entry with supersedes."""
        mock_llm_client.generate = AsyncMock(return_value=json.dumps({
            "current_state": {
                "text": "Решено использовать солнечные панели вместо термоэлектричества",
                "valid_from": "2025-04-09",
                "sources": ["msg003"],
            },
            "history": [
                {
                    "date": "2025-04-07",
                    "text": "Решено использовать термоэлектричество для питания станции",
                    "supersedes": ["термоэлектричество"],
                }
            ],
            "cross_links": [],
        }))

        editor = ArticleEditor(mock_llm_client)

        canceling_concepts = [
            Concept(
                concept_id="concept003",
                type="decision",
                content="Решено использовать солнечные панели вместо термоэлектричества",
                entities=["солнечные панели", "термоэлектричество"],
                supersedes_entity=["термоэлектричество"],
                source=ConceptSource(
                    message_id="msg003",
                    date="2025-04-09",
                    author="Мария",
                    chunk_id="chunk003",
                ),
            ),
        ]

        updated_article = await editor.update_article(sample_article, canceling_concepts)

        assert len(updated_article.history) == 1
        assert "термоэлектричество" in updated_article.history[0].supersedes
        assert "солнечные панели" in updated_article.current_state.text

    @pytest.mark.asyncio
    async def test_multiple_updates_accumulate_history(self, mock_llm_client):
        """Test that multiple updates accumulate in history."""
        editor = ArticleEditor(mock_llm_client)

        # Create article with initial state
        article = Article(
            slug="test_state",
            title="Test State",
            current_state=CurrentState(
                text="Первое состояние статьи",
                valid_from="2025-04-08",
                sources=["msg001"],
            ),
            history=[],
            cross_links=[],
            metadata=ArticleMetadata(
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            ),
        )

        # First update
        mock_llm_client.generate = AsyncMock(return_value=json.dumps({
            "current_state": {
                "text": "Второе состояние статьи",
                "valid_from": "2025-04-09",
                "sources": ["msg002"],
            },
            "history": [
                {
                    "date": "2025-04-08",
                    "text": "Первое состояние статьи",
                    "supersedes": [],
                }
            ],
            "cross_links": [],
        }))

        concepts_first = [
            Concept(
                concept_id="c1",
                type="statement",
                content="Второе состояние статьи",
                entities=["состояние"],
                supersedes_entity=[],
                source=ConceptSource(
                    message_id="msg002",
                    date="2025-04-09",
                    author="Автор",
                    chunk_id="chunk001",
                ),
            ),
        ]
        article = await editor.update_article(article, concepts_first)

        # Second update
        mock_llm_client.generate = AsyncMock(return_value=json.dumps({
            "current_state": {
                "text": "Третье состояние статьи",
                "valid_from": "2025-04-10",
                "sources": ["msg003"],
            },
            "history": [
                {
                    "date": "2025-04-09",
                    "text": "Второе состояние статьи",
                    "supersedes": [],
                }
            ],
            "cross_links": [],
        }))

        concepts_second = [
            Concept(
                concept_id="c2",
                type="statement",
                content="Третье состояние статьи",
                entities=["состояние"],
                supersedes_entity=[],
                source=ConceptSource(
                    message_id="msg003",
                    date="2025-04-10",
                    author="Автор",
                    chunk_id="chunk002",
                ),
            ),
        ]
        article = await editor.update_article(article, concepts_second)

        # Should have accumulated history entries
        assert len(article.history) >= 2


# =============================================================================
# Integration Tests - Full Pipeline with Mocks
# =============================================================================

class TestFullPipelineWithMocks:
    """Test complete pipeline with all components mocked."""

    @pytest.mark.asyncio
    async def test_full_pipeline_message_to_article(self, tmp_path, mock_config):
        """Test complete pipeline from message parsing to article creation."""
        from src.parser.base import Message

        # Create test message
        test_message = Message(
            message_id="msg001",
            date="2025-04-07",
            author="Иван",
            subject="Решение",
            body="Решено использовать термоэлектричество для питания станции.",
        )

        # Mock LLM
        mock_llm = MagicMock(spec=LLMClient)
        mock_llm.generate_json = AsyncMock(return_value=[
            {
                "type": "decision",
                "content": "Решено использовать термоэлектричество для питания станции",
                "entities": ["термоэлектричество", "станция"],
                "supersedes_entity": [],
            }
        ])
        mock_llm.generate = AsyncMock(return_value=json.dumps({
            "title": "Термоэлектричество",
            "slug": "termoelektrichestvo",
        }))

        # Mock dependencies
        mock_vector_store = MagicMock(spec=VectorStore)
        mock_vector_store.search = AsyncMock(return_value=[])

        mock_embedding = MagicMock()
        mock_embedding.embed = AsyncMock(return_value=[0.1, 0.2, 0.3])

        # Initialize components
        chunker = Chunker(window_size=100, overlap=20)
        extractor = FactExtractor(mock_llm)
        clusterer = Clusterer(
            vector_store=mock_vector_store,
            embedding_client=mock_embedding,
            similarity_threshold=0.75,
            min_concepts_for_article=1,
        )
        editor = ArticleEditor(mock_llm)

        # Pipeline step 1: Chunk
        chunks = chunker.chunk_message(test_message)
        assert len(chunks) > 0

        # Pipeline step 2: Extract
        all_concepts = await extractor.extract_batch(chunks)
        assert len(all_concepts) >= 1

        # Pipeline step 3: Cluster
        cluster_results = await clusterer.cluster_batch(all_concepts)
        finalized = clusterer.finalize_clusters(cluster_results)
        assert len(finalized) >= 1

        # Pipeline step 4: Create article
        if finalized and finalized[0].is_new_article:
            article = await editor.create_new(finalized[0].concepts)
            assert article.title is not None
            assert article.slug is not None

    @pytest.mark.asyncio
    async def test_pipeline_processes_multiple_messages(self, mock_config):
        """Test pipeline processes multiple messages."""
        from src.parser.base import Message

        messages = [
            Message(
                message_id="msg001",
                date="2025-04-07",
                author="Иван",
                subject="Тема 1",
                body="Первое сообщение с важным решением.",
            ),
            Message(
                message_id="msg002",
                date="2025-04-08",
                author="Петр",
                subject="Тема 2",
                body="Второе сообщение с новой информацией.",
            ),
        ]

        chunker = Chunker(window_size=100, overlap=20)
        all_chunks = chunker.chunk_messages(messages)

        assert len(all_chunks) >= 2
        assert all_chunks[0].source_message_id == "msg001"
        assert all_chunks[-1].source_message_id == "msg002"


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================

class TestPipelineEdgeCases:
    """Test pipeline edge cases and error handling."""

    @pytest.mark.asyncio
    async def test_parser_handles_unsupported_file_type(self, tmp_path):
        """Test that parser raises error for unsupported file types."""
        test_file = tmp_path / "test.xyz"
        test_file.write_text("Some content")

        with pytest.raises(ValueError) as exc_info:
            parse_file(test_file)

        assert "Unsupported file type" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_parser_handles_missing_file(self, tmp_path):
        """Test that parser raises error for missing files."""
        nonexistent = tmp_path / "does_not_exist.txt"

        with pytest.raises(FileNotFoundError):
            parse_file(nonexistent)

    @pytest.mark.asyncio
    async def test_chunker_handles_short_message(self, mock_config):
        """Test that chunker handles message shorter than window size."""
        from src.parser.base import Message
        short_message = Message(
            message_id="msg001",
            date="2025-04-07",
            author="Автор",
            subject="Короткое",
            body="Короткий текст",
        )
        chunker = Chunker(window_size=100, overlap=20)
        chunks = chunker.chunk_message(short_message)
        assert len(chunks) == 1
        assert chunks[0].text == short_message.body

    @pytest.mark.asyncio
    async def test_article_store_handles_nonexistent_article(self, article_store):
        """Test that article store returns None for missing articles."""
        result = await article_store.load("nonexistent_slug")
        assert result is None

    @pytest.mark.asyncio
    async def test_article_store_validates_slug(self, article_store):
        """Test that article store validates slugs."""
        with pytest.raises(ValueError) as exc_info:
            await article_store.save(Article(
                slug="invalid slug with spaces",
                title="Test",
                current_state=CurrentState(
                    text="Test content",
                    valid_from="2025-04-07",
                    sources=[],
                ),
                history=[],
                cross_links=[],
                metadata=ArticleMetadata(
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                ),
            ))

        assert "Invalid slug" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_editor_handles_empty_concepts(self, mock_llm_client, sample_article):
        """Test that editor returns unchanged article for empty concepts."""
        editor = ArticleEditor(mock_llm_client)

        result = await editor.update_article(sample_article, [])

        assert result.article_id == sample_article.article_id
        assert result.current_state == sample_article.current_state

    @pytest.mark.asyncio
    async def test_clusterer_handles_empty_concepts(self, mock_vector_store, mock_embedding_client):
        """Test that clusterer handles empty concept list."""
        clusterer = Clusterer(
            vector_store=mock_vector_store,
            embedding_client=mock_embedding_client,
            similarity_threshold=0.75,
            min_concepts_for_article=1,
        )

        batch_results = await clusterer.cluster_batch([])
        finalized = clusterer.finalize_clusters(batch_results)

        assert finalized == []

    @pytest.mark.asyncio
    async def test_extractor_handles_invalid_json_response(self, mock_llm_client, sample_chunk):
        """Test that extractor handles invalid JSON gracefully."""
        mock_llm_client.generate_json = AsyncMock(return_value="not valid json")

        extractor = FactExtractor(mock_llm_client)

        # Should return empty list or raise ValueError
        try:
            concepts = await extractor.extract(sample_chunk)
            # Either returns empty or raises - both are acceptable
            assert isinstance(concepts, list)
        except ValueError:
            pass  # Also acceptable


# =============================================================================
# Cross-Link Integration
# =============================================================================

class TestCrossLinks:
    """Test article cross-link functionality."""

    @pytest.mark.asyncio
    async def test_article_supports_cross_links(self, sample_article):
        """Test that article supports cross-links."""
        assert hasattr(sample_article, 'cross_links')
        assert isinstance(sample_article.cross_links, list)

    @pytest.mark.asyncio
    async def test_article_update_can_add_cross_links(self, mock_llm_client, sample_article):
        """Test that article update can create cross-links via LLM response."""
        mock_llm_client.generate = AsyncMock(return_value=json.dumps({
            "current_state": {
                "text": "Статья со ссылками",
                "valid_from": "2025-04-07",
                "sources": ["msg001"],
            },
            "history": [],
            "cross_links": [
                {"slug": "solar_panels", "title": "Солнечные панели", "reason": "explicit mention"},
            ],
        }))

        editor = ArticleEditor(mock_llm_client)

        concepts = [
            Concept(
                concept_id="c1",
                type="statement",
                content="Содержит ссылку на солнечные панели",
                entities=["солнечные панели"],
                supersedes_entity=[],
                source=ConceptSource(
                    message_id="msg001",
                    date="2025-04-07",
                    author="Автор",
                    chunk_id="chunk001",
                ),
            ),
        ]

        article = await editor.update_article(sample_article, concepts)

        assert len(article.cross_links) >= 1
        assert article.cross_links[0].slug == "solar_panels"


# =============================================================================
# Alias Integration
# =============================================================================

class TestArticleAliases:
    """Test article alias functionality."""

    def test_article_has_aliases_field(self, sample_article):
        """Test that article supports aliases."""
        assert hasattr(sample_article, 'aliases')
        assert isinstance(sample_article.aliases, list)

    def test_article_aliases_can_be_modified(self):
        """Test that article aliases can be modified."""
        now = datetime.utcnow()
        article = Article(
            slug="test_aliases",
            title="Test Article",
            aliases=["original_alias"],
            current_state=CurrentState(
                text="Test content",
                valid_from="2025-04-07",
                sources=["msg001"],
            ),
            history=[],
            cross_links=[],
            metadata=ArticleMetadata(
                created_at=now,
                updated_at=now,
            ),
        )

        article.aliases.append("new_alias")
        assert "new_alias" in article.aliases


# =============================================================================
# Model Validation Tests
# =============================================================================

class TestModelValidation:
    """Test Pydantic model validation."""

    def test_concept_validates_type(self):
        """Test that Concept validates type field."""
        with pytest.raises(ValueError):
            Concept(
                concept_id="test",
                type="invalid_type",  # Invalid
                content="Test content",
                entities=[],
                supersedes_entity=[],
                source=ConceptSource(
                    message_id="msg001",
                    date="2025-04-07",
                    author="Автор",
                    chunk_id="chunk001",
                ),
            )

    def test_article_requires_valid_dates(self):
        """Test that Article validates date formats."""
        now = datetime.utcnow()
        with pytest.raises(ValueError):
            Article(
                slug="test",
                title="Test",
                current_state=CurrentState(
                    text="Test content",
                    valid_from="invalid-date",  # Invalid format
                    sources=["msg001"],
                ),
                history=[],
                cross_links=[],
                metadata=ArticleMetadata(
                    created_at=now,
                    updated_at=now,
                ),
            )

    def test_history_entry_validates_date(self):
        """Test that HistoryEntry validates date format."""
        with pytest.raises(ValueError):
            HistoryEntry(
                date="2025/04/07",  # Invalid date (wrong delimiter)
                text="Test",
                supersedes=[],
            )
