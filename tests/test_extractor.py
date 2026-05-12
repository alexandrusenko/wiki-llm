"""Tests for the fact extractor."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from src.extractor.fact_extractor import FactExtractor
from src.chunker import Chunk
from src.models.concept import Concept, ConceptSource


@pytest.fixture
def sample_chunk() -> Chunk:
    """Create a sample chunk for testing."""
    return Chunk(
        text="The server deployment is scheduled for next Monday. John will handle the migration.",
        source_message_id="msg_test_001",
        chunk_id="msg_test_001_chunk_0",
        metadata={
            "date": "2024-01-15",
            "author": "Alice",
            "subject": "Deployment Plan",
            "chunk_index": 0,
        },
    )


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client."""
    return MagicMock()


class TestExtractConcepts:
    """Test suite for concept extraction from chunks."""

    @pytest.mark.asyncio
    async def test_extract_concepts_returns_list(self, sample_chunk: Chunk, mock_llm_client) -> None:
        """Test that extract returns a list of concepts."""
        mock_llm_client.generate_json = AsyncMock(return_value=[
            {
                "type": "statement",
                "content": "Server deployment is scheduled for next Monday.",
                "entities": ["server", "Monday"],
                "supersedes_entity": [],
            },
        ])

        extractor = FactExtractor(mock_llm_client)
        concepts = await extractor.extract(sample_chunk)

        assert isinstance(concepts, list)
        assert len(concepts) == 1
        assert isinstance(concepts[0], Concept)

    @pytest.mark.asyncio
    async def test_extract_concepts_from_multiple_statements(
        self, sample_chunk: Chunk, mock_llm_client
    ) -> None:
        """Test extraction of multiple concepts from single chunk."""
        mock_llm_client.generate_json = AsyncMock(return_value=[
            {
                "type": "statement",
                "content": "Server deployment is scheduled for next Monday.",
                "entities": ["server", "Monday"],
                "supersedes_entity": [],
            },
            {
                "type": "decision",
                "content": "John will handle the migration.",
                "entities": ["John", "migration"],
                "supersedes_entity": [],
            },
            {
                "type": "requirement",
                "content": "All team members must review the documentation.",
                "entities": ["team members", "documentation"],
                "supersedes_entity": [],
            },
        ])

        extractor = FactExtractor(mock_llm_client)
        concepts = await extractor.extract(sample_chunk)

        assert len(concepts) == 3
        assert concepts[0].type == "statement"
        assert concepts[1].type == "decision"
        assert concepts[2].type == "requirement"

    @pytest.mark.asyncio
    async def test_extract_concepts_source_metadata(self, sample_chunk: Chunk, mock_llm_client) -> None:
        """Test that concept source metadata is correctly populated."""
        mock_llm_client.generate_json = AsyncMock(return_value=[
            {
                "type": "statement",
                "content": "Test statement.",
                "entities": [],
                "supersedes_entity": [],
            },
        ])

        extractor = FactExtractor(mock_llm_client)
        concepts = await extractor.extract(sample_chunk)

        assert len(concepts) == 1
        source = concepts[0].source
        assert source.message_id == sample_chunk.source_message_id
        assert source.date == sample_chunk.metadata["date"]
        assert source.author == sample_chunk.metadata["author"]
        assert source.chunk_id == sample_chunk.chunk_id

    @pytest.mark.asyncio
    async def test_extract_handles_invalid_json(self, sample_chunk: Chunk, mock_llm_client) -> None:
        """Test that invalid JSON raises ValueError."""
        mock_llm_client.generate_json = AsyncMock(side_effect=ValueError("Invalid JSON"))

        extractor = FactExtractor(mock_llm_client)

        with pytest.raises(ValueError):
            await extractor.extract(sample_chunk)

    @pytest.mark.asyncio
    async def test_extract_handles_empty_response(self, sample_chunk: Chunk, mock_llm_client) -> None:
        """Test that empty JSON array returns empty list."""
        mock_llm_client.generate_json = AsyncMock(return_value=[])

        extractor = FactExtractor(mock_llm_client)
        concepts = await extractor.extract(sample_chunk)

        assert concepts == []

    @pytest.mark.asyncio
    async def test_extract_handles_wrapped_response(self, sample_chunk: Chunk, mock_llm_client) -> None:
        """Test that LLM response wrapped in object is parsed correctly."""
        mock_llm_client.generate_json = AsyncMock(return_value={
            "concepts": [
                {
                    "type": "statement",
                    "content": "Extracted concept.",
                    "entities": ["concept"],
                    "supersedes_entity": [],
                },
            ],
        })

        extractor = FactExtractor(mock_llm_client)
        concepts = await extractor.extract(sample_chunk)

        assert len(concepts) == 1
        assert concepts[0].content == "Extracted concept."


class TestConceptModelValidation:
    """Test suite for Concept model validation."""

    def test_concept_requires_type(self) -> None:
        """Test that Concept requires valid type."""
        source = ConceptSource(
            message_id="msg_001",
            date="2024-01-15",
            author="Alice",
            chunk_id="msg_001_chunk_0",
        )

        with pytest.raises(Exception):  # pydantic ValidationError
            Concept(
                type="invalid_type",  # not in Literal
                content="Test content",
                entities=[],
                supersedes_entity=[],
                source=source,
            )

    def test_concept_requires_non_empty_content(self) -> None:
        """Test that Concept requires non-empty content."""
        source = ConceptSource(
            message_id="msg_001",
            date="2024-01-15",
            author="Alice",
            chunk_id="msg_001_chunk_0",
        )

        with pytest.raises(Exception):  # pydantic ValidationError
            Concept(
                type="statement",
                content="",  # min_length=1
                entities=[],
                supersedes_entity=[],
                source=source,
            )

    def test_concept_valid_types(self) -> None:
        """Test that all valid concept types are accepted."""
        source = ConceptSource(
            message_id="msg_001",
            date="2024-01-15",
            author="Alice",
            chunk_id="msg_001_chunk_0",
        )

        valid_types = ["statement", "decision", "requirement", "question"]
        for type_val in valid_types:
            concept = Concept(
                type=type_val,
                content="Valid concept content.",
                entities=[],
                supersedes_entity=[],
                source=source,
            )
            assert concept.type == type_val

    def test_concept_source_date_pattern(self) -> None:
        """Test that ConceptSource requires YYYY-MM-DD date format."""
        with pytest.raises(Exception):  # pydantic ValidationError
            ConceptSource(
                message_id="msg_001",
                date="01-15-2024",  # wrong format
                author="Alice",
                chunk_id="msg_001_chunk_0",
            )

        # Valid format should work
        source = ConceptSource(
            message_id="msg_001",
            date="2024-01-15",  # correct format
            author="Alice",
            chunk_id="msg_001_chunk_0",
        )
        assert source.date == "2024-01-15"

    def test_concept_default_uuid(self) -> None:
        """Test that Concept generates UUID if not provided."""
        source = ConceptSource(
            message_id="msg_001",
            date="2024-01-15",
            author="Alice",
            chunk_id="msg_001_chunk_0",
        )

        concept = Concept(
            type="statement",
            content="Test content.",
            entities=[],
            supersedes_entity=[],
            source=source,
        )

        assert concept.concept_id is not None
        assert len(concept.concept_id) > 0

    def test_concept_with_entities(self) -> None:
        """Test that Concept accepts entities list."""
        source = ConceptSource(
            message_id="msg_001",
            date="2024-01-15",
            author="Alice",
            chunk_id="msg_001_chunk_0",
        )

        concept = Concept(
            type="statement",
            content="Meeting scheduled with team.",
            entities=["meeting", "team"],
            supersedes_entity=[],
            source=source,
        )

        assert concept.entities == ["meeting", "team"]

    def test_concept_with_supersedes(self) -> None:
        """Test that Concept accepts supersedes_entity list."""
        source = ConceptSource(
            message_id="msg_001",
            date="2024-01-15",
            author="Alice",
            chunk_id="msg_001_chunk_0",
        )

        concept = Concept(
            type="decision",
            content="New workflow replaces old process.",
            entities=["workflow", "process"],
            supersedes_entity=["old process"],
            source=source,
        )

        assert concept.supersedes_entity == ["old process"]


class TestExtractBatch:
    """Test suite for batch extraction."""

    @pytest.mark.asyncio
    async def test_extract_batch_multiple_chunks(self, mock_llm_client) -> None:
        """Test batch extraction of multiple chunks."""
        chunks = [
            Chunk(
                text=f"Chunk {i} content.",
                source_message_id=f"msg_{i}",
                chunk_id=f"msg_{i}_chunk_0",
                metadata={"date": "2024-01-15", "author": "Test", "subject": "Test", "chunk_index": 0},
            )
            for i in range(3)
        ]

        mock_llm_client.generate_json = AsyncMock(return_value=[
            {"type": "statement", "content": "Extracted from chunk", "entities": [], "supersedes_entity": []}
        ])

        extractor = FactExtractor(mock_llm_client)
        all_concepts = await extractor.extract_batch(chunks)

        assert len(all_concepts) == 3

    @pytest.mark.asyncio
    async def test_extract_batch_handles_exception(self, mock_llm_client) -> None:
        """Test that batch extraction continues despite individual failures."""
        chunks = [
            Chunk(
                text=f"Chunk {i}",
                source_message_id=f"msg_{i}",
                chunk_id=f"msg_{i}_chunk_0",
                metadata={"date": "2024-01-15", "author": "Test", "subject": "Test", "chunk_index": 0},
            )
            for i in range(3)
        ]

        # First call succeeds, second fails
        mock_llm_client.generate_json = AsyncMock(
            side_effect=[
                [{"type": "statement", "content": "Success", "entities": [], "supersedes_entity": []}],
                Exception("LLM failure"),
                [{"type": "statement", "content": "Third success", "entities": [], "supersedes_entity": []}],
            ]
        )

        extractor = FactExtractor(mock_llm_client)
        all_concepts = await extractor.extract_batch(chunks)

        # Should have 2 successful extractions
        assert len(all_concepts) == 2

    @pytest.mark.asyncio
    async def test_extract_batch_empty_list(self, mock_llm_client) -> None:
        """Test batch extraction with empty chunk list."""
        extractor = FactExtractor(mock_llm_client)
        concepts = await extractor.extract_batch([])

        assert concepts == []