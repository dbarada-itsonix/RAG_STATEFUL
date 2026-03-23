"""End-to-end ingestion pipeline: load → chunk → embed → store."""
from __future__ import annotations

import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import List

from core.config import settings
from core.logger import get_logger
from core.utils import batched, elapsed
from database.vector_store import VectorStore
from ingestion.chunking import Chunk, DocumentChunker
from ingestion.loader import DocumentLoader
from llm.embedding import embedding_model

logger = get_logger(__name__)


@dataclass
class IngestionStats:
    total_pages: int
    total_chunks: int
    embedded_chunks: int
    collection_name: str


class DataIngestionPipeline:
    """Orchestrates the full document ingestion workflow."""

    BATCH_SIZE: int = 64

    def __init__(self) -> None:
        self.loader = DocumentLoader()
        self.chunker = DocumentChunker()
        self.vector_store = VectorStore()

    def run(self, force_reingest: bool = False) -> IngestionStats:
        """Run the pipeline.  Skip if collection already exists unless *force_reingest*."""
        if not force_reingest and self.vector_store.collection_exists():
            count = self.vector_store.count()
            logger.info(
                "Collection '%s' already exists with %d entities. "
                "Pass force_reingest=True to re-ingest.",
                settings.milvus_collection,
                count,
            )
            return IngestionStats(
                total_pages=0,
                total_chunks=0,
                embedded_chunks=count,
                collection_name=settings.milvus_collection,
            )

        if force_reingest and self.vector_store.collection_exists():
            logger.warning("Force re-ingest: dropping existing collection.")
            self.vector_store.drop_collection()

        start = time.time()

        # 1. Load
        documents = self.loader.load_pdfs()

        # 2. Chunk
        chunks: List[Chunk] = self.chunker.chunk_documents(documents)

        # 2a. Prepend one LLM-generated overview chunk per source document.
        # These high-level summaries make meta-queries ("What are the main topics?")
        # retrieve meaningful context instead of arbitrary body chunks.
        chunks = self._add_document_summaries(chunks)

        # 3. Embed & store in batches
        embedded = 0
        for batch in batched(chunks, self.BATCH_SIZE):
            texts = [c.text for c in batch]
            embeddings = embedding_model.embed_texts(texts)

            records = [
                {
                    "id":          c.id,
                    "text":        c.text,
                    "source":      c.source,
                    "chunk_index": c.chunk_index,
                    "summary":     c.summary,
                    "embedding":   emb,
                }
                for c, emb in zip(batch, embeddings)
            ]
            self.vector_store.insert(records)
            embedded += len(batch)
            logger.info(
                "[%s] Ingested %d / %d chunks ...",
                elapsed(start),
                embedded,
                len(chunks),
            )

        logger.info("Ingestion complete in %s", elapsed(start))

        # ── Persist audit record to SQL DB ──────────────────────────────────
        stats = IngestionStats(
            total_pages=len(documents),
            total_chunks=len(chunks),
            embedded_chunks=embedded,
            collection_name=settings.milvus_collection,
        )
        self._record_ingestion_run(stats, forced=force_reingest)
        return stats

    @staticmethod
    def _add_document_summaries(chunks: List[Chunk]) -> List[Chunk]:
        """Generate one overview chunk per source document and prepend it to the list."""
        from llm.llm import llm_client

        by_source: dict[str, List[Chunk]] = defaultdict(list)
        for chunk in chunks:
            by_source[chunk.source].append(chunk)

        summary_chunks: List[Chunk] = []
        for source, src_chunks in by_source.items():
            # Use the first 8 chunks as a representative sample to stay within token limits.
            sample = "\n\n".join(c.text for c in src_chunks[:8])
            prompt = (
                f"Summarize the main topics, key concepts, and overall scope of the "
                f"following document content in 4-6 sentences:\n\n{sample}"
            )
            try:
                summary_text = llm_client.generate(
                    [{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=350,
                )
                summary_chunks.append(Chunk(
                    id=str(uuid.uuid4()),
                    text=f"[Document Overview \u2014 {source}]\n{summary_text}",
                    source=source,
                    chunk_index=-1,
                    summary=summary_text,
                ))
                logger.info("Generated overview chunk for '%s'", source)
            except Exception as exc:
                logger.warning("Could not generate overview for '%s': %s", source, exc)

        return summary_chunks + chunks

    @staticmethod
    def _record_ingestion_run(stats: IngestionStats, forced: bool) -> None:
        from database.connection import SQLDatabase
        from database.models import IngestionRunModel

        SQLDatabase.create_tables()
        with SQLDatabase.session() as db:
            db.add(IngestionRunModel(
                collection_name=stats.collection_name,
                total_pages=stats.total_pages,
                total_chunks=stats.total_chunks,
                embedded_chunks=stats.embedded_chunks,
                forced=forced,
            ))
        logger.info("Ingestion run recorded in SQL DB.")


