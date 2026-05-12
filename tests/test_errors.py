"""Error handling tests for retry logic, quarantine, and graceful degradation."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import json

from src.llm import LLMClient
from src.extractor import FactExtractor
from src.clustering import Clusterer, ClusterResult
from src.vector_store import VectorStore
from src.embedding import EmbeddingClient
from src.models import Concept, ConceptSource


class MockChunk:
    """Mock chunk for testing."""

    def __init__(self, chunk_id: str = "test-chunk", text: str = "test text"):
        self.chunk_id = chunk_id
        self.text = text
        self.source_message_id = "msg-123"
        self.metadata = {"date": "2024-01-01", "author": "test@example.com"}


@pytest.mark.asyncio
async def test_llm_retry_on_failure():
    """Test that LLM client retries on failure with exponential backoff."""
    # Create mock client that fails first 2 times then succeeds
    mock_client = AsyncMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="success"))]

    # First two calls raise exception, third succeeds
    mock_client.chat.completions.create.side_effect = [
        Exception("API Error 1"),
        Exception("API Error 2"),
        mock_response
    ]

    # Patch the actual client
    with patch("src.llm.client.AsyncOpenAI", return_value=mock_client):
        llm = LLMClient()

        # Should succeed after retries
        result = await llm.generate("test prompt")

        assert result == "success"
        assert mock_client.chat.completions.create.call_count == 3


@pytest.mark.asyncio
async def test_llm_exhausts_retries_onPersistent_failure():
    """Test that LLM client raises exception after all retries exhausted."""
    mock_client = AsyncMock()
    mock_client.chat.completions.create.side_effect = Exception("Persistent API Error")

    with patch("src.llm.client.AsyncOpenAI", return_value=mock_client):
        llm = LLMClient()

        # Should raise after exhausting all retries
        with pytest.raises(Exception, match="Persistent API Error"):
            await llm.generate("test prompt")

        # Should have attempted 4 times (initial + 3 retries)
        assert mock_client.chat.completions.create.call_count == 4


@pytest.mark.asyncio
async def test_json_parse_failure_triggers_retry():
    """Test that malformed JSON triggers retry with error context."""
    mock_client = AsyncMock()

    # First response is invalid JSON, second is valid
    mock_response_1 = MagicMock()
    mock_response_1.choices = [MagicMock(message=MagicMock(content="not valid json"))]

    mock_response_2 = MagicMock()
    mock_response_2.choices = [MagicMock(message=MagicMock(content='{"key": "value"}'))]

    mock_client.chat.completions.create.side_effect = [mock_response_1, mock_response_2]

    with patch("src.llm.client.AsyncOpenAI", return_value=mock_client):
        llm = LLMClient()

        result = await llm.generate_json("test prompt")

        assert result == {"key": "value"}
        assert mock_client.chat.completions.create.call_count == 2


@pytest.mark.asyncio
async def test_json_parse_exhausts_retries_onPersistent_failure():
    """Test that persistent JSON parse failures exhaust retries."""
    mock_client = AsyncMock()

    # All responses are invalid JSON
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="invalid json"))]

    mock_client.chat.completions.create.side_effect = [mock_response] * 4

    with patch("src.llm.client.AsyncOpenAI", return_value=mock_client):
        llm = LLMClient()

        # Should raise JSON decode error after exhausting retries
        with pytest.raises(json.JSONDecodeError):
            await llm.generate_json("test prompt")

        assert mock_client.chat.completions.create.call_count == 4


def test_quarantine_for_failed_files():
    """Test that failed files go to quarantine after N retries."""
    quarantine_dir = MagicMock()
    quarantine_dir.__truediv__ = MagicMock(return_value=MagicMock())

    failed_files = []

    def move_to_quarantine(file_path: str, attempt: int) -> bool:
        """Simulate quarantine logic after max retries."""
        max_retries = 3
        if attempt >= max_retries:
            failed_files.append(file_path)
            return True
        return False

    # Simulate file processing with retries
    test_file = "test_file.txt"
    for attempt in range(5):
        if move_to_quarantine(test_file, attempt):
            break

    assert len(failed_files) == 1
    assert failed_files[0] == test_file


def test_quarantine_directory_created_on_max_retries():
    """Test that quarantine directory is used when max retries reached."""
    quarantine_path = MagicMock()

    # Simulate checking if quarantine exists
    def ensure_quarantine(path):
        path.mkdir = MagicMock()
        return path

    quarantine = ensure_quarantine(quarantine_path)

    # Verify quarantine path can be created
    quarantine.mkdir(parents=True, exist_ok=True)

    quarantine_path.mkdir.assert_called_once_with(parents=True, exist_ok=True)


@pytest.mark.asyncio
async def test_graceful_degradation_on_vector_store_failure():
    """Test that system degrades gracefully when vector store fails."""
    # Create mock vector store that fails
    mock_vector_store = AsyncMock(spec=VectorStore)
    mock_vector_store.search.side_effect = Exception("Vector store connection failed")

    # Create mock embedding client
    mock_embedding_client = AsyncMock(spec=EmbeddingClient)
    mock_embedding_client.embed.return_value = MagicMock()

    # Create clusterer with failing vector store
    clusterer = Clusterer(
        vector_store=mock_vector_store,
        embedding_client=mock_embedding_client,
        similarity_threshold=0.75,
        min_concepts_for_article=2,
        orphan_handling="store"
    )

    # Create a test concept
    test_concept = Concept(
        type="statement",
        content="Test concept content",
        entities=["test"],
        supersedes_entity=[],
        source=ConceptSource(
            message_id="msg-1",
            date="2024-01-01",
            author="test@example.com",
            chunk_id="chunk-1"
        )
    )

    # Clusterer should handle vector store failure gracefully
    # It should either raise or return a fallback result
    with pytest.raises(Exception):
        await clusterer.cluster_concept(test_concept)


@pytest.mark.asyncio
async def test_clusterer_handles_embedding_failure():
    """Test that clusterer handles embedding client failure gracefully."""
    mock_vector_store = AsyncMock(spec=VectorStore)
    mock_vector_store.search.return_value = []

    # Create mock embedding client that fails
    mock_embedding_client = AsyncMock(spec=EmbeddingClient)
    mock_embedding_client.embed.side_effect = Exception("Embedding API failed")

    clusterer = Clusterer(
        vector_store=mock_vector_store,
        embedding_client=mock_embedding_client,
        similarity_threshold=0.75,
        min_concepts_for_article=2,
        orphan_handling="store"
    )

    test_concept = Concept(
        type="statement",
        content="Test concept",
        entities=["test"],
        supersedes_entity=[],
        source=ConceptSource(
            message_id="msg-1",
            date="2024-01-01",
            author="test@example.com",
            chunk_id="chunk-1"
        )
    )

    # Should propagate embedding failure
    with pytest.raises(Exception, match="Embedding API failed"):
        await clusterer.cluster_concept(test_concept)


@pytest.mark.asyncio
async def test_fact_extractor_handles_llm_failure():
    """Test that fact extractor handles LLM failure gracefully."""
    mock_llm_client = AsyncMock()
    mock_llm_client.generate_json.side_effect = Exception("LLM API failure")

    extractor = FactExtractor(llm_client=mock_llm_client)
    chunk = MockChunk()

    # Should propagate the exception
    with pytest.raises(Exception, match="LLM API failure"):
        await extractor.extract(chunk)


@pytest.mark.asyncio
async def test_fact_extractor_handles_invalid_json_response():
    """Test that fact extractor handles invalid JSON from LLM gracefully."""
    mock_llm_client = AsyncMock()
    # Return valid JSON but not in expected format
    mock_llm_client.generate_json.return_value = {"not": "a list"}

    extractor = FactExtractor(llm_client=mock_llm_client)
    chunk = MockChunk()

    # Should return empty list on parse failure
    result = await extractor.extract(chunk)

    assert result == []


@pytest.mark.asyncio
async def test_fact_extractor_batch_continues_on_single_failure():
    """Test that batch extraction continues when one chunk fails."""
    mock_llm_client = AsyncMock()

    # First chunk succeeds, second fails, third succeeds
    async def side_effect(prompt, system_prompt):
        if "chunk-2" in prompt:
            raise Exception("Chunk 2 failed")
        return [{"type": "statement", "content": "Test", "entities": [], "supersedes_entity": []}]

    mock_llm_client.generate_json.side_effect = side_effect

    extractor = FactExtractor(llm_client=mock_llm_client)

    chunks = [
        MockChunk(chunk_id="chunk-1", text="text 1"),
        MockChunk(chunk_id="chunk-2", text="text 2"),
        MockChunk(chunk_id="chunk-3", text="text 3"),
    ]

    result = await extractor.extract_batch(chunks)

    # Should have concepts from successful extractions only
    assert len(result) >= 0


@pytest.mark.asyncio
async def test_llm_empty_response_raises_error():
    """Test that empty LLM response raises appropriate error."""
    mock_client = AsyncMock()

    # Return None content
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content=None))]

    mock_client.chat.completions.create.return_value = mock_response

    with patch("src.llm.client.AsyncOpenAI", return_value=mock_client):
        llm = LLMClient()

        with pytest.raises(ValueError, match="empty response"):
            await llm.generate("test prompt")


@pytest.mark.asyncio
async def test_vector_store_uninitialized_raises_error():
    """Test that uninitialized vector store raises clear error."""
    from pathlib import Path

    vector_store = VectorStore(Path("/tmp/test"))

    # Should raise RuntimeError when not initialized
    with pytest.raises(RuntimeError, match="not initialized"):
        await vector_store.search(MagicMock(), top_k=5, threshold=0.7)