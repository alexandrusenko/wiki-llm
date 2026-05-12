"""Async chunk processor with concurrency control."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.chunker import Chunk
    from src.extractor import FactExtractor
    from src.models import Concept


class ChunkProcessor:
    """Async chunk processor with semaphore-based concurrency control."""

    def __init__(self, extractor: "FactExtractor", max_concurrent: int = 5) -> None:
        """Initialize chunk processor.

        Args:
            extractor: FactExtractor instance for processing chunks.
            max_concurrent: Maximum number of concurrent LLM calls. Defaults to 5.
        """
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        self._extractor = extractor
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def _process_with_semaphore(self, chunk: "Chunk") -> list["Concept"]:
        """Internal method to process chunk with semaphore control.

        Args:
            chunk: Chunk to process.

        Returns:
            List of extracted concepts from the chunk.
        """
        async with self._semaphore:
            return await self._extractor.extract(chunk)

    async def process_stream(
        self, chunks: AsyncIterator["Chunk"]
    ) -> AsyncIterator[list["Concept"]]:
        """Process chunks from async iterator with concurrency limit.

        Uses semaphore to limit concurrent LLM calls. Yields results as they complete.

        Args:
            chunks: Async iterator of chunks to process.

        Yields:
            List of extracted concepts for each completed chunk.
        """
        # Initialize with first chunk
        try:
            first_chunk = await chunks.__anext__()
        except StopAsyncIteration:
            return

        # Start processing first chunk
        pending: asyncio.Task[list["Concept"]] = asyncio.create_task(
            self._process_with_semaphore(first_chunk)
        )
        next_pending: asyncio.Task[list["Concept"]] | None = None

        try:
            async for chunk in chunks:
                # Schedule next chunk while current is processing
                next_pending = asyncio.create_task(self._process_with_semaphore(chunk))
                # Yield current result
                yield await pending
                pending = next_pending
                next_pending = None
            # Yield the last pending result
            yield await pending
        except Exception as exc:
            pending.cancel()
            if next_pending is not None:
                next_pending.cancel()
            raise

    async def process_batch(self, chunks: list["Chunk"]) -> list["Concept"]:
        """Process all chunks with concurrency limit, return all results.

        Args:
            chunks: List of chunks to process.

        Returns:
            Flat list of all extracted concepts from all chunks.
        """
        if not chunks:
            return []

        tasks = [self._process_with_semaphore(chunk) for chunk in chunks]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_concepts: list["Concept"] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logging.error(
                    "Batch processing failed for chunk %s: %s",
                    chunks[i].chunk_id,
                    result,
                )
                continue
            all_concepts.extend(result)

        return all_concepts


def get_processor(extractor: "FactExtractor", max_concurrent: int = 5) -> ChunkProcessor:
    """Factory function to create a ChunkProcessor.

    Args:
        extractor: FactExtractor instance for processing chunks.
        max_concurrent: Maximum number of concurrent LLM calls. Defaults to 5.

    Returns:
        Configured ChunkProcessor instance.
    """
    return ChunkProcessor(extractor=extractor, max_concurrent=max_concurrent)