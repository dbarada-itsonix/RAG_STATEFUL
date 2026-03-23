"""HuggingFace embedding model with lazy loading."""
from __future__ import annotations

from typing import List, Optional

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
    """Lazy-loaded HuggingFace embedding wrapper.

    Using ``BAAI/bge-*`` models with separate query/document prefixes
    produces significantly better retrieval quality than symmetric models.
    """

    def __init__(self) -> None:
        self._model: Optional[HuggingFaceEmbedding] = None

    @property
    def model(self) -> HuggingFaceEmbedding:
        if self._model is None:
            logger.info("Loading embedding model: %s", settings.hf_embedding_model)
            self._model = HuggingFaceEmbedding(
                model_name=settings.hf_embedding_model,
                embed_batch_size=32,
            )
        return self._model

    def embed_query(self, text: str) -> List[float]:
        """Embed a *query* string (uses query-side instruction if available)."""
        return self.model.get_query_embedding(text)

    def embed_text(self, text: str) -> List[float]:
        """Embed a *document* text string."""
        return self.model.get_text_embedding(text)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Batch-embed a list of document texts."""
        return self.model.get_text_embedding_batch(texts, show_progress=True)


# Module-level singleton — shared across the entire process.
embedding_model = EmbeddingModel()

