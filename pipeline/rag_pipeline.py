"""End-to-end conversational RAG pipeline.

Steps:
  1. Condense  — rewrite follow-up query into standalone question (last 4 turns)
  2. Retrieve  — dense ANN search in Milvus with the condensed question
  3. Inject    — build prompt with [summary + recent turns + docs + question]
  4. Generate  — OpenAI produces a grounded answer

Hybrid memory:
  • recent_turns → last 8 raw messages (immediate conversational flow)
  • summary      → compressed older history (every 5 exchanges)
  • retrieved docs → factual knowledge from Milvus
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from core.logger import get_logger
from llm.llm import llm_client
from llm.prompts import prompts
from retrieval.query_rewriter import query_rewriter
from retrieval.retriever import retriever
from session.session_manager import session_manager

logger = get_logger(__name__)


@dataclass
class RAGResponse:
    answer: str
    session_id: str
    rewritten_query: str
    retrieved_sources: List[str] = field(default_factory=list)


class RAGPipeline:

    def run(
        self,
        user_message: str,
        session_id: Optional[str] = None,
        user_id: str = "default",
    ) -> RAGResponse:
        session = session_manager.get_or_create_session(session_id, user_id)
        sid = session.session_id

        recent_turns = session_manager.get_recent_history(sid)
        session_manager.add_message(sid, "user", user_message)

        rewritten_query = query_rewriter.rewrite(user_message, recent_turns)

        results = retriever.retrieve(rewritten_query)

        rolling_summary = session_manager.get_summary(sid)
        summary_section = (
            prompts.SUMMARY_SECTION.format(summary=rolling_summary)
            if rolling_summary else ""
        )

        recent_text = "\n".join(f"{m.role.capitalize()}: {m.content}" for m in recent_turns)
        recent_section = f"Recent conversation:\n{recent_text}\n\n" if recent_text else ""

        context = "\n\n---\n\n".join(
            f"[Source: {r.metadata.get('source', 'unknown')}]\n{r.text}"
            for r in results
        )

        generation_prompt = prompts.RAG_GENERATION.format(
            summary_section=summary_section + recent_section,
            context=context,
            question=rewritten_query,
        )

        answer = llm_client.generate([{"role": "user", "content": generation_prompt}])

        session_manager.add_message(sid, "assistant", answer)
        sources = sorted({r.metadata.get("source", "unknown") for r in results})
        logger.info("Pipeline complete [session=%s]", sid)

        return RAGResponse(
            answer=answer,
            session_id=sid,
            rewritten_query=rewritten_query,
            retrieved_sources=sources,
        )


rag_pipeline = RAGPipeline()
