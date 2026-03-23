"""All prompt templates — aligned with LlamaIndex's condense_question pattern."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PromptTemplates:

    # Mirrors LlamaIndex's CondenseQuestionChatEngine internal prompt exactly.
    # Takes chat history + follow-up → standalone question for clean retrieval.
    QUERY_REWRITE: str = (
        "Given the following conversation between a human and an AI assistant "
        "and a follow up question from the human, rephrase the follow up question "
        "to be a standalone question that captures all necessary context from the "
        "conversation history.\n\n"
        "Chat History:\n{history}\n"
        "Follow Up Input: {question}\n"
        "Standalone Question:"
    )

    # Generation prompt: receives summary + recent turns + retrieved docs + question.
    RAG_GENERATION: str = (
        "You are a knowledgeable AI assistant. "
        "Answer the question by analyzing and synthesizing the provided context documents. "
        "If the retrieved context is insufficient to answer, say so clearly.\n\n"
        "{summary_section}"
        "Context Documents:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )

    SUMMARIZATION: str = (
        "Summarize the following conversation into 3-5 concise sentences. "
        "Capture key topics, decisions, and unresolved questions. "
        "This summary preserves conversation state — not factual knowledge.\n\n"
        "Conversation:\n{conversation}\n\n"
        "Summary:"
    )

    SUMMARY_SECTION: str = "Conversation Summary:\n{summary}\n\n"


prompts = PromptTemplates()

