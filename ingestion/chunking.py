"""Semantic document chunking using LlamaIndex SentenceSplitter."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document

from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """A single text chunk ready for embedding."""

    id: str
    text: str
    source: str
    chunk_index: int
    summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocumentChunker:
    """Splits LlamaIndex Documents into overlapping sentence-aware chunks."""

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        self._splitter: Optional[SentenceSplitter] = None
        self._chunk_size = chunk_size or settings.chunk_size
        self._chunk_overlap = chunk_overlap or settings.chunk_overlap

    @property
    def splitter(self) -> SentenceSplitter:
        if self._splitter is None:
            self._splitter = SentenceSplitter(
                chunk_size=self._chunk_size,
                chunk_overlap=self._chunk_overlap,
            )
        return self._splitter

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """Convert a list of LlamaIndex Documents into :class:`Chunk` objects."""
        nodes = self.splitter.get_nodes_from_documents(documents)
        logger.info(
            "Chunked %d pages into %d nodes (size=%d, overlap=%d)",
            len(documents),
            len(nodes),
            self._chunk_size,
            self._chunk_overlap,
        )

        chunks: List[Chunk] = []
        for idx, node in enumerate(nodes):
            source = (
                node.metadata.get("file_name")
                or node.metadata.get("source", "unknown")
            )
            chunks.append(
                Chunk(
                    id=str(uuid.uuid4()),
                    text=node.get_content(),
                    source=source,
                    chunk_index=idx,
                    metadata=node.metadata,
                )
            )
        return chunks

