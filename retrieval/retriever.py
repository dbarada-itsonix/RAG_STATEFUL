"""Dense retrieval from Milvus using query embeddings."""
from __future__ import annotations

from typing import List, Optional

from core.config import settings
from core.logger import get_logger
from database.vector_store import SearchResult, VectorStore
from llm.embedding import embedding_model

logger = get_logger(__name__)


class Retriever:
    """Embeds a query and retrieves top-K candidates from the vector store."""

    def __init__(self) -> None:
        # VectorStore is lazily connected; do not instantiate at import time
        # so tests / CLI tools can start without a live Milvus.
        self._vector_store: Optional[VectorStore] = None

    @property
    def vector_store(self) -> VectorStore:
        if self._vector_store is None:
            self._vector_store = VectorStore()
        return self._vector_store

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """Embed *query* and return the top-*top_k* most similar documents."""
        k = top_k or settings.top_k
        query_embedding = embedding_model.embed_query(query)
        results = self.vector_store.search(query_embedding, top_k=k)
        logger.info(
            "Retrieved %d candidates for query: '%s'",
            len(results),
            query[:80],
        )
        return results


retriever = Retriever()

