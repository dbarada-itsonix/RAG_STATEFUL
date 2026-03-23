"""Load raw documents from the local data directory using LlamaIndex."""
from __future__ import annotations

from pathlib import Path
from typing import List

from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document

from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)


class DocumentLoader:
    """Loads PDFs from a directory via LlamaIndex :class:`SimpleDirectoryReader`."""

    def __init__(self, data_dir: str | None = None) -> None:
        self.data_dir = Path(data_dir or settings.data_dir)

    def load_pdfs(self) -> List[Document]:
        """Return a list of LlamaIndex :class:`Document` objects, one per page."""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

        pdf_files = list(self.data_dir.glob("*.pdf"))
        if not pdf_files:
            raise ValueError(f"No PDF files found in {self.data_dir}")

        logger.info("Found %d PDF(s) in '%s'", len(pdf_files), self.data_dir)

        reader = SimpleDirectoryReader(
            input_dir=str(self.data_dir),
            required_exts=[".pdf"],
            recursive=False,
        )
        documents = reader.load_data()
        logger.info("Loaded %d pages/document nodes total", len(documents))
        return documents

