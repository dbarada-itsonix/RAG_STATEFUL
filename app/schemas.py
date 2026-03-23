"""Pydantic request / response models for the FastAPI layer."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Query endpoint
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User's message")
    session_id: Optional[str] = Field(None, description="Existing session ID (omit to start a new session)")
    user_id: str = Field("default", description="Identifier for the user")


class QueryResponse(BaseModel):
    answer: str
    session_id: str
    rewritten_query: str
    retrieved_sources: List[str]


# ---------------------------------------------------------------------------
# Ingestion endpoint
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    force_reingest: bool = Field(
        False,
        description="Drop existing collection and re-ingest all PDFs from scratch",
    )


class IngestResponse(BaseModel):
    total_pages: int
    total_chunks: int
    embedded_chunks: int
    collection_name: str


# ---------------------------------------------------------------------------
# Session endpoints
# ---------------------------------------------------------------------------


class SessionInfo(BaseModel):
    session_id: str
    user_id: str
    turn_count: int
    has_summary: bool

