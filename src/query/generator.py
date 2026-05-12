"""Answer generator for RAG answer generation."""

from __future__ import annotations

from src.llm import LLMClient
from src.query.context_builder import QueryContext


ANSWER_GENERATION_PROMPT = """Ответь на вопрос, используя ТОЛЬКО предоставленный контекст. 
Если информации недостаточно, скажи об этом прямо.
Не выдумывай информацию, которой нет в контексте.

Контекст:
{context}

Вопрос: {question}

Ответ:"""


class AnswerGenerator:
    """Generates answers from question and contexts using LLM."""

    def __init__(self, llm_client: LLMClient) -> None:
        """Initialize answer generator.

        Args:
            llm_client: LLM client for text generation.
        """
        self._llm = llm_client

    async def generate(
        self,
        question: str,
        contexts: list[QueryContext]
    ) -> str:
        """Generate answer from question and contexts.

        Args:
            question: User question to answer.
            contexts: List of query contexts from retrieval.

        Returns:
            Generated answer text.
        """
        context_str = self._format_context(contexts)
        prompt = ANSWER_GENERATION_PROMPT.format(
            context=context_str,
            question=question
        )
        return await self._llm.generate(prompt)

    def _format_context(self, contexts: list[QueryContext]) -> str:
        """Format multiple contexts into a single string.

        Args:
            contexts: List of query contexts to format.

        Returns:
            Formatted context string with sources and metadata.
        """
        parts = []
        for i, ctx in enumerate(contexts, start=1):
            part = f"[Источник {i}]\n"
            part += f"Актуальная информация ({ctx.valid_from}):\n{ctx.article_text}\n"
            if ctx.sources:
                part += f"\nИсточники: {', '.join(ctx.sources)}\n"
            if ctx.history:
                history_lines = [
                    f"- [{entry['date']}] {entry['text']}"
                    for entry in ctx.history
                ]
                part += f"\nИстория изменений:\n" + "\n".join(history_lines) + "\n"
            if ctx.cross_link_texts:
                part += f"\nСвязанные разделы:\n" + "\n".join(f"  • {t}" for t in ctx.cross_link_texts) + "\n"
            parts.append(part)
        return "\n---\n".join(parts)