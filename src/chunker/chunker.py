"""Sliding window chunker implementation."""

from dataclasses import dataclass

from src.config import get_config
from src.parser.base import Message


@dataclass
class Chunk:
    """Chunk of text with metadata."""

    text: str
    source_message_id: str
    chunk_id: str  # format: "{message_id}_chunk_{index}"
    metadata: dict  # date, author, subject, chunk_index


class Chunker:
    """Sliding window text chunker."""

    def __init__(self, window_size: int | None = None, overlap: int | None = None) -> None:
        """Initialize chunker with configurable window and overlap.

        Args:
            window_size: Maximum characters per chunk. Defaults to config value.
            overlap: Characters overlapping between chunks. Defaults to config value.
        """
        config = get_config()
        self._window_size = window_size if window_size is not None else config.chunking.window_size
        self._overlap = overlap if overlap is not None else config.chunking.overlap

        if self._window_size <= 0:
            raise ValueError("window_size must be positive")
        if self._overlap >= self._window_size:
            raise ValueError("overlap must be smaller than window_size")

    def chunk_message(self, message: Message) -> list[Chunk]:
        """Split message body into overlapping chunks.

        Args:
            message: Message to chunk.

        Returns:
            List of Chunk objects.
        """
        text = message.body
        chunks: list[Chunk] = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = min(start + self._window_size, len(text))
            chunk_text = text[start:end]

            chunk = Chunk(
                text=chunk_text,
                source_message_id=message.message_id,
                chunk_id=f"{message.message_id}_chunk_{chunk_index}",
                metadata={
                    "date": message.date,
                    "author": message.author,
                    "subject": message.subject,
                    "chunk_index": chunk_index,
                },
            )
            chunks.append(chunk)
            chunk_index += 1
            start += self._window_size - self._overlap

        return chunks

    def chunk_messages(self, messages: list[Message]) -> list[Chunk]:
        """Chunk multiple messages.

        Args:
            messages: List of messages to chunk.

        Returns:
            Flat list of all chunks from all messages.
        """
        all_chunks: list[Chunk] = []
        for message in messages:
            all_chunks.extend(self.chunk_message(message))
        return all_chunks