"""Condense follow-up questions into standalone queries."""
from __future__ import annotations

from typing import List

from core.logger import get_logger
from llm.llm import llm_client
from llm.prompts import prompts
from session.session_manager import Message

logger = get_logger(__name__)


class QueryRewriter:
    """Condenses follow-up questions into standalone queries using the shared LLM client."""

    def rewrite(self, query: str, history: List[Message]) -> str:
        """Return a standalone version of *query* using last 4 raw turns.

        Falls back to the original query if no history or if the LLM call fails.
        """
        if not history:
            return query

        chat_history = "\n".join(
            f"{m.role.capitalize()}: {m.content}" for m in history[-4:]
        )
        prompt = prompts.QUERY_REWRITE.format(history=chat_history, question=query)

        try:
            rewritten = llm_client.generate(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=256,
            )
            logger.info("Condensed: '%s' → '%s'", query, rewritten)
            return rewritten or query
        except Exception as exc:
            logger.warning("Condensation failed, using original query: %s", exc)
            return query


query_rewriter = QueryRewriter()

