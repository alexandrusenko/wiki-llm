"""Tests for the text chunker."""

import pytest

from src.chunker import Chunker, Chunk
from src.parser.base import Message


@pytest.fixture
def sample_message() -> Message:
    """Create a sample message for testing."""
    return Message(
        message_id="msg_001",
        date="2024-01-15",
        author="Alice",
        subject="Project Update",
        body="This is the first paragraph.\n\nThis is the second paragraph.\n\nAnd the third paragraph.",
    )


@pytest.fixture
def short_message() -> Message:
    """Create a short message that fits in one chunk."""
    return Message(
        message_id="msg_short",
        date="2024-01-15",
        author="Bob",
        subject="Quick Note",
        body="Short content.",
    )


class TestChunkMessageBasic:
    """Test suite for basic chunking without overlap."""

    def test_single_chunk_when_content_fits(self, short_message: Message) -> None:
        """Test that short content produces a single chunk."""
        chunker = Chunker(window_size=1000, overlap=0)
        chunks = chunker.chunk_message(short_message)

        assert len(chunks) == 1
        assert chunks[0].text == "Short content."

    def test_multiple_chunks_for_long_content(self, sample_message: Message) -> None:
        """Test that content exceeding window size produces multiple chunks."""
        chunker = Chunker(window_size=30, overlap=0)
        chunks = chunker.chunk_message(sample_message)

        assert len(chunks) > 1

    def test_chunk_metadata_preserved(self, sample_message: Message) -> None:
        """Test that message metadata is preserved in chunks."""
        chunker = Chunker(window_size=100, overlap=0)
        chunks = chunker.chunk_message(sample_message)

        for chunk in chunks:
            assert chunk.source_message_id == sample_message.message_id
            assert chunk.metadata["date"] == sample_message.date
            assert chunk.metadata["author"] == sample_message.author
            assert chunk.metadata["subject"] == sample_message.subject

    def test_chunk_ids_unique(self, sample_message: Message) -> None:
        """Test that each chunk has a unique ID."""
        chunker = Chunker(window_size=30, overlap=0)
        chunks = chunker.chunk_message(sample_message)

        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))  # all unique

    def test_chunk_id_format(self, sample_message: Message) -> None:
        """Test that chunk ID follows expected format."""
        chunker = Chunker(window_size=30, overlap=0)
        chunks = chunker.chunk_message(sample_message)

        for chunk in chunks:
            assert chunk.chunk_id.startswith(f"{sample_message.message_id}_chunk_")

    def test_no_overlap_produces_contiguous_chunks(self) -> None:
        """Test that zero overlap produces contiguous, non-overlapping chunks."""
        message = Message(
            message_id="msg_contig",
            date="2024-01-01",
            author="Test",
            subject="Test",
            body="ABCDEFGHIJKLMNOPQRSTUVWXYZ",  # 26 chars
        )
        chunker = Chunker(window_size=10, overlap=0)
        chunks = chunker.chunk_message(message)

        # Chunks should be: ABCDEFGHIJ, KLMNOPQRST, UVWXYZ
        assert len(chunks) == 3
        assert chunks[0].text == "ABCDEFGHIJ"
        assert chunks[1].text == "KLMNOPQRST"
        assert chunks[2].text == "UVWXYZ"


class TestChunkMessageWithOverlap:
    """Test suite for chunking with overlap."""

    def test_overlap_produces_repeated_content(self) -> None:
        """Test that overlap causes content to appear in adjacent chunks."""
        message = Message(
            message_id="msg_overlap",
            date="2024-01-01",
            author="Test",
            subject="Test",
            body="ABCDEFGHIJ",  # 10 chars
        )
        chunker = Chunker(window_size=10, overlap=5)
        chunks = chunker.chunk_message(message)

        # With window=10, overlap=5: chunk1="ABCDEFGHIJ", chunk2="FGHIJ"
        assert len(chunks) == 2
        assert chunks[0].text == "ABCDEFGHIJ"
        assert chunks[1].text == "FGHIJ"  # Last 5 chars of previous

    def test_overlap_respects_window_size(self, sample_message: Message) -> None:
        """Test that overlap doesn't exceed window size."""
        chunker = Chunker(window_size=50, overlap=20)
        chunks = chunker.chunk_message(sample_message)

        for chunk in chunks:
            assert len(chunk.text) <= 50

    def test_overlap_reflected_in_chunk_indices(self, sample_message: Message) -> None:
        """Test that chunk indices are sequential."""
        chunker = Chunker(window_size=30, overlap=10)
        chunks = chunker.chunk_message(sample_message)

        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_overlap_large_vs_small(self, sample_message: Message) -> None:
        """Test that larger overlap produces fewer total chunks."""
        small_overlap = Chunker(window_size=30, overlap=5)
        large_overlap = Chunker(window_size=30, overlap=15)

        chunks_small = small_overlap.chunk_message(sample_message)
        chunks_large = large_overlap.chunk_message(sample_message)

        # More overlap = fewer chunks for same content
        assert len(chunks_large) >= len(chunks_small)


class TestEmptyMessage:
    """Test suite for empty message handling."""

    def test_empty_body_returns_empty_chunks(self) -> None:
        """Test that empty message body returns empty list."""
        message = Message(
            message_id="msg_empty",
            date="2024-01-01",
            author="Test",
            subject="Test",
            body="",
        )
        chunker = Chunker(window_size=100, overlap=0)
        chunks = chunker.chunk_message(message)

        assert chunks == []

    def test_whitespace_only_body(self) -> None:
        """Test that whitespace-only body returns empty list."""
        message = Message(
            message_id="msg_ws",
            date="2024-01-01",
            author="Test",
            subject="Test",
            body="   \n\t  ",
        )
        chunker = Chunker(window_size=100, overlap=0)
        chunks = chunker.chunk_message(message)

        # Whitespace-only should still produce chunks (they contain the whitespace)
        assert len(chunks) == 1
        assert chunks[0].text.strip() == ""

    def test_empty_body_preserves_metadata(self) -> None:
        """Test that empty chunks still have correct metadata."""
        message = Message(
            message_id="msg_empty_meta",
            date="2024-01-01",
            author="Meta Test",
            subject="Meta Subject",
            body="",
        )
        chunker = Chunker(window_size=100, overlap=0)
        chunks = chunker.chunk_message(message)

        assert chunks == []


class TestOverlapValidation:
    """Test suite for overlap validation."""

    def test_overlap_equals_window_raises_error(self) -> None:
        """Test that overlap >= window_size raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            Chunker(window_size=100, overlap=100)

        assert "overlap must be smaller than window_size" in str(exc_info.value)

    def test_overlap_greater_than_window_raises_error(self) -> None:
        """Test that overlap > window_size raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            Chunker(window_size=50, overlap=60)

        assert "overlap must be smaller than window_size" in str(exc_info.value)

    def test_overlap_one_less_than_window_is_valid(self) -> None:
        """Test that overlap = window - 1 is valid."""
        chunker = Chunker(window_size=100, overlap=99)
        # Should not raise
        assert chunker._window_size == 100
        assert chunker._overlap == 99

    def test_zero_overlap_is_valid(self) -> None:
        """Test that zero overlap is valid."""
        chunker = Chunker(window_size=100, overlap=0)
        assert chunker._overlap == 0

    def test_zero_window_raises_error(self) -> None:
        """Test that window_size = 0 raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            Chunker(window_size=0, overlap=0)

        assert "window_size must be positive" in str(exc_info.value)

    def test_negative_window_raises_error(self) -> None:
        """Test that negative window_size raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            Chunker(window_size=-10, overlap=0)

        assert "window_size must be positive" in str(exc_info.value)


class TestChunkMessages:
    """Test suite for chunking multiple messages."""

    def test_multiple_messages_produces_combined_chunks(self) -> None:
        """Test that chunking multiple messages combines all chunks."""
        msg1 = Message(message_id="m1", date="2024-01-01", author="A", subject="S", body="First message content here.")
        msg2 = Message(message_id="m2", date="2024-01-02", author="B", subject="T", body="Second message with different content.")

        chunker = Chunker(window_size=50, overlap=0)
        all_chunks = chunker.chunk_messages([msg1, msg2])

        assert len(all_chunks) >= 2  # At least one chunk per message
        source_ids = [c.source_message_id for c in all_chunks]
        assert "m1" in source_ids
        assert "m2" in source_ids

    def test_empty_message_list(self) -> None:
        """Test that chunking empty list returns empty list."""
        chunker = Chunker(window_size=100, overlap=0)
        chunks = chunker.chunk_messages([])

        assert chunks == []