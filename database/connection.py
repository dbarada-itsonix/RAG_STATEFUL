"""Database connection management.

Provides two independent connection managers:
- :class:`MilvusConnection`  — singleton for the Milvus vector store.
- :class:`SQLDatabase`       — SQLAlchemy engine + scoped session factory for
                               the relational database (SQLite in dev,
                               PostgreSQL / MySQL in production).
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Generator

from pymilvus import connections
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, scoped_session, sessionmaker

from core.config import settings
from core.logger import get_logger

logger = get_logger(__name__)
_milvus_lock = threading.Lock()


# ---------------------------------------------------------------------------
# SQLite WAL pragma (no-op for other engines)
# ---------------------------------------------------------------------------


@event.listens_for(Engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    """Enable WAL mode for SQLite to allow concurrent readers."""
    if "sqlite" in settings.database_url:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


# ---------------------------------------------------------------------------
# SQLAlchemy (relational DB)
# ---------------------------------------------------------------------------


class SQLDatabase:
    """Lazily-initialised SQLAlchemy engine and scoped session factory.

    Usage::

        with SQLDatabase.session() as db:
            db.add(some_model)
            db.commit()
    """

    _engine: Engine | None = None
    _SessionFactory: scoped_session | None = None
    _init_lock = threading.Lock()

    @classmethod
    def _initialise(cls) -> None:
        with cls._init_lock:
            if cls._engine is not None:
                return
            cls._engine = create_engine(
                settings.database_url,
                # Pool settings: disabled for SQLite (uses StaticPool implicitly),
                # but sane defaults for Postgres/MySQL.
                pool_pre_ping=True,
                echo=False,
            )
            factory = sessionmaker(
                bind=cls._engine,
                autocommit=False,
                autoflush=False,
                expire_on_commit=False,
            )
            cls._SessionFactory = scoped_session(factory)
            logger.info("SQLAlchemy engine ready: %s", settings.database_url.split("@")[-1])

    @classmethod
    def create_tables(cls) -> None:
        """Create all tables defined in :mod:`database.models` (idempotent)."""
        from database.models import Base  # local import avoids circular deps

        cls._initialise()
        Base.metadata.create_all(cls._engine)
        logger.info("Relational DB tables created / verified.")

    @classmethod
    @contextmanager
    def session(cls) -> Generator[Session, None, None]:
        """Yield a transactional SQLAlchemy session; auto-rollback on error."""
        cls._initialise()
        db: Session = cls._SessionFactory()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            cls._SessionFactory.remove()

    @classmethod
    def dispose(cls) -> None:
        """Close all connections in the pool (call at shutdown)."""
        if cls._engine:
            cls._engine.dispose()
            logger.info("SQLAlchemy engine disposed.")


# ---------------------------------------------------------------------------
# Milvus (vector store)
# ---------------------------------------------------------------------------


class MilvusConnection:
    """Singleton connection manager for Milvus."""

    _connected: bool = False

    @classmethod
    def connect(cls) -> None:
        """Establish connection if not already connected."""
        with _milvus_lock:
            if not cls._connected:
                connections.connect(
                    alias="default",
                    host=settings.milvus_host,
                    port=settings.milvus_port,
                )
                cls._connected = True
                logger.info(
                    "Connected to Milvus at %s:%s",
                    settings.milvus_host,
                    settings.milvus_port,
                )

    @classmethod
    def disconnect(cls) -> None:
        """Gracefully close the Milvus connection."""
        with _milvus_lock:
            if cls._connected:
                connections.disconnect("default")
                cls._connected = False
                logger.info("Disconnected from Milvus")

    @classmethod
    def is_connected(cls) -> bool:
        return cls._connected

