"""LLM-based fact extraction from text chunks."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from src.llm import LLMClient
from src.models import Concept, ConceptSource
from src.chunker import Chunk

logger = logging.getLogger(__name__)

FACT_EXTRACTION_PROMPT = """Ты – экстрактор фактов из деловой переписки. Извлеки все атомарные утверждения в JSON-массиве.
Для каждого утверждения:
  - type: "statement" | "decision" | "requirement" | "question"
  - content: Одно точное предложение, передающее суть. Используй формат "Субъект + действие + объект".
  - entities: массив ключевых именованных сущностей (люди, технологии, числа, материалы)
  - supersedes_entity: массив сущностей/понятий, которые это утверждение явно отменяет/заменяет. Если нет – пустой массив.
Не добавляй информацию, отсутствующую в тексте.
Верни только JSON массив, без пояснений."""


class FactExtractor:
    """LLM-based fact extractor from text chunks."""

    def __init__(self, llm_client: LLMClient) -> None:
        """Initialize fact extractor.

        Args:
            llm_client: LLM client for generation.
        """
        self._llm_client = llm_client

    async def extract(self, chunk: Chunk) -> list[Concept]:
        """Extract concepts from a chunk using LLM.

        Args:
            chunk: Text chunk to extract from.

        Returns:
            List of extracted Concept objects.
        """
        try:
            response = await self._llm_client.generate_json(
                prompt=chunk.text,
                system_prompt=FACT_EXTRACTION_PROMPT,
            )
            concepts_data = self._parse_json_response(response, chunk)
            return self._build_concepts(concepts_data, chunk)

        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse JSON for chunk %s: %s", chunk.chunk_id, exc)
            return []
        except Exception as exc:
            logger.error("Failed to extract concepts from chunk %s: %s", chunk.chunk_id, exc)
            raise

    async def extract_batch(self, chunks: list[Chunk]) -> list[Concept]:
        """Extract concepts from multiple chunks.

        Args:
            chunks: List of chunks to process.

        Returns:
            Flat list of all extracted concepts.
        """
        tasks = [self.extract(chunk) for chunk in chunks]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        all_concepts: list[Concept] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error("Batch extraction failed for chunk %s: %s", chunks[i].chunk_id, result)
                continue
            all_concepts.extend(result)

        return all_concepts

    def _parse_json_response(self, response: Any, chunk: Chunk) -> list[dict[str, Any]]:
        """Parse and validate JSON response from LLM.

        Args:
            response: Raw JSON response (dict or list).
            chunk: Source chunk for error logging.

        Returns:
            List of concept dictionaries.

        Raises:
            ValueError: If response is not a list.
        """
        if isinstance(response, list):
            return response

        # LLMs sometimes wrap arrays in objects despite prompt
        if isinstance(response, dict):
            if len(response) == 1 and isinstance(next(iter(response.values())), list):
                return next(iter(response.values()))

        raise ValueError(f"Expected JSON array, got {type(response).__name__}")

    def _build_source(self, concept_dict: dict[str, Any], chunk: Chunk) -> ConceptSource:
        """Build ConceptSource from chunk metadata.

        Args:
            concept_dict: Parsed concept dictionary (unused, kept for interface).
            chunk: Source chunk.

        Returns:
            ConceptSource with chunk metadata.
        """
        metadata = chunk.metadata
        return ConceptSource(
            message_id=chunk.source_message_id,
            date=metadata.get("date", ""),
            author=metadata.get("author", ""),
            chunk_id=chunk.chunk_id,
        )

    def _build_concepts(self, concepts_data: list[dict[str, Any]], chunk: Chunk) -> list[Concept]:
        """Build Concept objects from parsed data.

        Args:
            concepts_data: List of concept dictionaries from LLM.
            chunk: Source chunk for building metadata.

        Returns:
            List of Concept objects.
        """
        source = self._build_source({}, chunk)
        concepts: list[Concept] = []
        for concept_dict in concepts_data:
            concept_dict_copy = {k: v for k, v in concept_dict.items() if k != "source"}
            concept_dict_copy["source"] = source
            try:
                concepts.append(Concept(**concept_dict_copy))
            except Exception as exc:
                logger.warning("Skipping invalid concept in chunk %s: %s", chunk.chunk_id, exc)
                continue
        return concepts