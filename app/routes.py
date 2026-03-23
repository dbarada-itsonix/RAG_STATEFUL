"""FastAPI route definitions."""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, HTTPException

from app.schemas import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SessionInfo,
)
from core.logger import get_logger
from ingestion.data_ingestion import DataIngestionPipeline
from pipeline.rag_pipeline import rag_pipeline
from session.session_manager import session_manager

logger = get_logger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@router.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


@router.post("/query", response_model=QueryResponse, tags=["rag"])
def query(request: QueryRequest) -> QueryResponse:
    """Run the full RAG pipeline for one user turn."""
    try:
        result = rag_pipeline.run(
            user_message=request.message,
            session_id=request.session_id,
            user_id=request.user_id,
        )
        return QueryResponse(
            answer=result.answer,
            session_id=result.session_id,
            rewritten_query=result.rewritten_query,
            retrieved_sources=result.retrieved_sources,
        )
    except Exception as exc:
        logger.error("Query failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


@router.post("/ingest", response_model=IngestResponse, tags=["ingestion"])
def ingest(request: IngestRequest) -> IngestResponse:
    """Load PDFs from the data/ directory and populate Milvus."""
    try:
        pipeline = DataIngestionPipeline()
        stats = pipeline.run(force_reingest=request.force_reingest)
        return IngestResponse(
            total_pages=stats.total_pages,
            total_chunks=stats.total_chunks,
            embedded_chunks=stats.embedded_chunks,
            collection_name=stats.collection_name,
        )
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------


@router.get("/sessions", response_model=List[SessionInfo], tags=["sessions"])
def list_sessions(user_id: str = None) -> List[SessionInfo]:
    sessions = session_manager.list_sessions(user_id=user_id)
    return [
        SessionInfo(
            session_id=s.session_id,
            user_id=s.user_id,
            turn_count=s.exchange_count,
            has_summary=bool(s.summary),
        )
        for s in sessions
    ]


@router.delete("/sessions/{session_id}", tags=["sessions"])
def delete_session(session_id: str) -> dict:
    deleted = session_manager.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": session_id}

