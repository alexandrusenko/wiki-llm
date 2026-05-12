"""LLM client with retry logic for text generation."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Literal

from openai import AsyncOpenAI

from src.config import get_config


class LLMClient:
    """LLM client with retry logic and exponential backoff."""

    def __init__(
        self,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        """Initialize LLM client with optional overrides.

        Args:
            model: Model name. Defaults to config value.
            temperature: Sampling temperature. Defaults to config value.
            max_tokens: Maximum tokens to generate. Defaults to config value.
        """
        config = get_config()
        self._model = model or config.article_editor.llm_model
        self._temperature = temperature or config.article_editor.temperature
        self._max_tokens = max_tokens or config.article_editor.max_tokens
        self._client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """Generate text with LLM. Retry up to 3 times with exponential backoff.

        Args:
            prompt: User prompt for generation.
            system_prompt: Optional system prompt.

        Returns:
            Generated text content.

        Raises:
            OpenAIError: The last exception if all retries fail.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        last_error: Exception | None = None
        delays = (1, 2, 4)

        for attempt in range(4):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                )
                content = response.choices[0].message.content
                if content is None:
                    raise ValueError("LLM returned empty response")
                return content
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < 3:
                    await asyncio.sleep(delays[attempt])

        if last_error is not None:
            raise last_error
        raise RuntimeError("LLM generation failed without exception")

    async def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> dict:
        """Generate JSON with LLM. Parse response as JSON.

        Args:
            prompt: User prompt for generation.
            system_prompt: Optional system prompt.

        Returns:
            Parsed JSON response as dictionary.

        Raises:
            ValueError: If JSON parsing fails after retries.
            OpenAIError: If API call fails after retries.
        """
        base_system = system_prompt or ""
        system_with_instruction = (
            f"{base_system}\n\n"
            "You must respond with ONLY valid JSON, no markdown or explanation."
        ).strip()

        last_error: Exception | None = None
        delays = (1, 2, 4)

        for attempt in range(4):
            try:
                content = await self.generate(prompt, system_with_instruction)
                return json.loads(content)
            except json.JSONDecodeError as exc:
                last_error = exc
                if attempt < 3:
                    await asyncio.sleep(delays[attempt])

        if last_error is not None:
            raise last_error
        raise RuntimeError("JSON generation failed without exception")


def get_llm_client() -> LLMClient:
    """Get LLM client from config.

    Returns:
        LLMClient instance with config-based settings.
    """
    return LLMClient()
