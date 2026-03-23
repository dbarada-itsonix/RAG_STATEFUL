"""Milvus-backed vector store: schema, indexing, insert, and search."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    utility,
)

from core.config import settings
from core.logger import get_logger
from database.connection import MilvusConnection

logger = get_logger(__name__)


@dataclass
class SearchResult:
    """A single retrieval hit from Milvus."""

    id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class VectorStore:
    """High-level interface to a Milvus collection."""

    def __init__(self) -> None:
        MilvusConnection.connect()
        self._collection: Optional[Collection] = None

    # ------------------------------------------------------------------
    # Schema & collection lifecycle
    # ------------------------------------------------------------------

    def _build_schema(self) -> CollectionSchema:
        fields = [
            FieldSchema(name="id",          dtype=DataType.VARCHAR,      max_length=256,   is_primary=True),
            FieldSchema(name="text",         dtype=DataType.VARCHAR,      max_length=65_535),
            FieldSchema(name="source",       dtype=DataType.VARCHAR,      max_length=512),
            FieldSchema(name="chunk_index",  dtype=DataType.INT64),
            FieldSchema(name="summary",      dtype=DataType.VARCHAR,      max_length=4_096),
            FieldSchema(name="embedding",    dtype=DataType.FLOAT_VECTOR, dim=settings.embedding_dim),
        ]
        return CollectionSchema(fields=fields, description="RAG document store")

    def _create_index(self) -> None:
        self._collection.create_index(
            field_name="embedding",
            index_params={
                "index_type": "HNSW",
                "metric_type": "COSINE",
                "params": {"M": 16, "efConstruction": 200},
            },
        )
        logger.info("HNSW index created on 'embedding' field")

    def get_or_create_collection(self) -> Collection:
        """Return the collection, creating it (with index) if absent."""
        if self._collection is not None:
            return self._collection

        if utility.has_collection(settings.milvus_collection):
            self._collection = Collection(settings.milvus_collection)
        else:
            self._collection = Collection(
                name=settings.milvus_collection,
                schema=self._build_schema(),
            )
            self._create_index()
            logger.info("Created collection '%s'", settings.milvus_collection)

        self._collection.load()
        return self._collection

    def collection_exists(self) -> bool:
        return utility.has_collection(settings.milvus_collection)

    def drop_collection(self) -> None:
        if self.collection_exists():
            utility.drop_collection(settings.milvus_collection)
            self._collection = None
            logger.warning("Dropped collection '%s'", settings.milvus_collection)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def insert(self, records: List[Dict[str, Any]]) -> None:
        """Insert a batch of records."""
        collection = self.get_or_create_collection()
        data = [
            [r["id"]          for r in records],
            [r["text"]        for r in records],
            [r["source"]      for r in records],
            [r["chunk_index"] for r in records],
            [r.get("summary", "") for r in records],
            [r["embedding"]   for r in records],
        ]
        collection.insert(data)
        collection.flush()
        logger.debug("Inserted %d records", len(records))

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        query_embedding: List[float],
        top_k: Optional[int] = None,
    ) -> List[SearchResult]:
        """ANN cosine search; returns ranked :class:`SearchResult` list."""
        collection = self.get_or_create_collection()
        k = top_k or settings.top_k

        raw = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"ef": 128}},
            limit=k,
            output_fields=["id", "text", "source", "chunk_index", "summary"],
        )

        results: List[SearchResult] = []
        for hit in raw[0]:
            results.append(
                SearchResult(
                    id=hit.entity.get("id"),
                    text=hit.entity.get("text"),
                    score=float(hit.score),
                    metadata={
                        "source":      hit.entity.get("source"),
                        "chunk_index": hit.entity.get("chunk_index"),
                        "summary":     hit.entity.get("summary"),
                    },
                )
            )
        return results

    def count(self) -> int:
        """Number of entities currently in the collection."""
        return self.get_or_create_collection().num_entities

