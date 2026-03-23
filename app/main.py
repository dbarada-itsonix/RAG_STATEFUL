"""FastAPI application entrypoint."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI

from app.routes import router
from core.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup / shutdown hooks."""
    logger.info("Starting Stateful RAG API ...")
    # Ensure relational DB tables exist at startup.
    from database.connection import SQLDatabase
    SQLDatabase.create_tables()
    yield
    # Clean up connections on shutdown.
    from database.connection import MilvusConnection
    MilvusConnection.disconnect()
    SQLDatabase.dispose()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="Stateful RAG API",
    description="Conversational RAG with session memory, query rewriting, and Milvus.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(router, prefix="/api/v1")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

