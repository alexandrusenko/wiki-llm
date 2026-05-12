"""LLM-based article editor for updating Wiki articles."""

from __future__ import annotations

import json
import re
from datetime import datetime

from src.llm import LLMClient
from src.models import Article, Concept, CurrentState, HistoryEntry, CrossLink
from src.models.article import ArticleMetadata


ARTICLE_EDITOR_PROMPT = """Ты — редактор Wiki-статьи проекта. Дана текущая статья (JSON) и новые факты (концепты). Твоя задача — сгенерировать обновлённую статью в формате JSON согласно схеме:
- current_state.text: краткая сводка самого актуального состояния, основанная на всех свежих фактах. Если факт отменяет предыдущий, старый в current_state не попадает.
- current_state.valid_from: дата (YYYY-MM-DD) самого нового определяющего факта.
- current_state.sources: массив message_id, откуда взято текущее состояние.
- history: массив записей о предыдущих состояниях в обратном хронологическом порядке, каждая с полями date, text, supersedes (массив описаний того, что устарело).
- cross_links: массив {slug, title, reason}. Можешь оставить пустым, если нет явных ссылок.
Включай только те факты, которые есть в предоставленных концептах. Не выдумывай новые.
Верни только JSON, без пояснений."""


def _parse_date(date_str: str) -> str:
    """Validate and normalize date string to YYYY-MM-DD format."""
    if re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        return date_str
    raise ValueError(f"Invalid date format: {date_str}")


def _extract_json_from_response(response: str) -> dict:
    """Extract JSON from LLM response, handling potential markdown wrapper."""
    response = response.strip()
    if response.startswith("```json"):
        response = response[7:]
    elif response.startswith("```"):
        response = response[3:]
    if response.endswith("```"):
        response = response[:-3]
    response = response.strip()
    return json.loads(response)


class ArticleEditor:
    """LLM-based article editor for updating Wiki articles."""

    def __init__(self, llm_client: LLMClient) -> None:
        """Initialize article editor with LLM client.

        Args:
            llm_client: LLM client for generating article updates.
        """
        self._llm = llm_client

    async def update_article(
        self, article: Article, new_concepts: list[Concept]
    ) -> Article:
        """Update article with new concepts.

        Args:
            article: Current article to update.
            new_concepts: New concepts (facts) to incorporate.

        Returns:
            Updated Article with new current_state and history entry.
        """
        if not new_concepts:
            return article  # no-op, nothing to update

        article_json = article.model_dump_json(indent=2)
        concepts_json = json.dumps(
            [
                {
                    "content": c.content,
                    "type": c.type,
                    "entities": c.entities,
                    "supersedes_entity": c.supersedes_entity,
                    "message_id": c.source.message_id,
                    "date": c.source.date,
                }
                for c in new_concepts
            ],
            indent=2,
            ensure_ascii=False,
        )

        prompt = f"""Текущая статья:
{article_json}

Новые концепты:
{concepts_json}

Обнови статью согласно инструкциям выше."""

        response = await self._llm.generate(prompt, ARTICLE_EDITOR_PROMPT)

        old_current_state = article.current_state
        old_valid_from = old_current_state.valid_from

        try:
            updated_data = _extract_json_from_response(response)
            new_current_state = CurrentState(
                text=updated_data["current_state"]["text"],
                valid_from=_parse_date(updated_data["current_state"]["valid_from"]),
                sources=updated_data["current_state"]["sources"],
            )

            history_entry = HistoryEntry(
                date=old_valid_from,
                text=old_current_state.text,
                supersedes=updated_data.get("history", [{}])[0].get("supersedes", [])
                if updated_data.get("history")
                else [],
            )

            cross_links = [
                CrossLink(
                    slug=link["slug"],
                    title=link["title"],
                    reason=link["reason"],
                )
                for link in updated_data.get("cross_links", [])
            ]
        except Exception as exc:
            raise ValueError(f"Failed to parse LLM response as Article: {exc}. Response: {response}")

        history_entries = list(article.history) + [history_entry]
        for hist in updated_data.get("history", []):
            if hist.get("date") != old_valid_from:
                history_entries.append(
                    HistoryEntry(
                        date=_parse_date(hist["date"]),
                        text=hist["text"],
                        supersedes=hist.get("supersedes", []),
                    )
                )

        now = datetime.utcnow()
        updated_article = Article(
            article_id=article.article_id,
            slug=article.slug,
            title=article.title,
            aliases=article.aliases,
            current_state=new_current_state,
            history=history_entries,
            cross_links=cross_links,
            metadata=ArticleMetadata(
                created_at=article.metadata.created_at,
                updated_at=now,
                embedding=article.metadata.embedding,
            ),
        )

        return updated_article

    async def create_new(
        self, concepts: list[Concept], suggested_title: str | None = None
    ) -> Article:
        """Create new article from concepts (new cluster).

        Args:
            concepts: List of concepts to form the article.
            suggested_title: Optional suggested title for the article.

        Returns:
            New Article initialized from concepts.
        """
        concepts_json = json.dumps(
            [
                {
                    "content": c.content,
                    "type": c.type,
                    "entities": c.entities,
                    "supersedes_entity": c.supersedes_entity,
                    "message_id": c.source.message_id,
                    "date": c.source.date,
                }
                for c in concepts
            ],
            indent=2,
            ensure_ascii=False,
        )

        title_prompt = f"""Сгенерируй JSON с полями:
- title: краткое название статьи (1-5 слов)
- slug: URL-friendly идентификатор (нижний_регистр_через_подчёркивания)

Концепты:
{concepts_json}

Верни только JSON."""

        title_response = await self._llm.generate(title_prompt)
        title_data = _extract_json_from_response(title_response)

        title = suggested_title or title_data.get("title", "Новая статья")
        slug = title_data.get("slug", re.sub(r"\s+", "_", title.lower()))

        sorted_concepts = sorted(concepts, key=lambda c: c.source.date, reverse=True)
        if not sorted_concepts:
            raise ValueError("Cannot create article from empty concepts list")
        first_concept = sorted_concepts[0]

        current_state = CurrentState(
            text=first_concept.content,
            valid_from=first_concept.source.date,
            sources=[first_concept.source.message_id],
        )

        now = datetime.utcnow()
        new_article = Article(
            slug=slug,
            title=title,
            current_state=current_state,
            history=[],
            cross_links=[],
            metadata=ArticleMetadata(
                created_at=now,
                updated_at=now,
                embedding=None,
            ),
        )

        return new_article