"""OpenAI LLM client with lazy initialisation."""
from __future__ import annotations

from typing import List, Optional

from openai import OpenAI

from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Thin wrapper around the OpenAI chat-completions API."""

    def __init__(self) -> None:
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            if not settings.openai_api_key:
                raise EnvironmentError("OPENAI_API_KEY is not set in .env")
            self._client = OpenAI(api_key=settings.openai_api_key)
        return self._client

    def generate(
        self,
        messages: List[dict],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1_024,
    ) -> str:
        """Send *messages* and return the assistant reply as plain text."""
        response = self.client.chat.completions.create(
            model=model or settings.openai_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        return content.strip() if content else ""


# Module-level singleton.
llm_client = LLMClient()

