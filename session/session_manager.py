"""Hybrid memory: keep last 8 raw turns for immediate context + rolling summary every 5 exchanges."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy import select

from core.logger import get_logger
from database.connection import SQLDatabase
from database.models import MessageModel, SessionModel

logger = get_logger(__name__)

# Hybrid memory constants
_RAW_TURNS_TO_KEEP = 8    # recent messages kept verbatim (immediate context)
_SUMMARISE_EVERY  = 5     # summarise after every N complete exchanges (user+assistant)


@dataclass
class Message:
    role: str
    content: str


@dataclass
class Session:
    session_id: str
    user_id: str
    messages: List[Message] = field(default_factory=list)  # last _RAW_TURNS_TO_KEEP raw turns
    summary: str = ""                                       # compressed older history
    exchange_count: int = 0                                  # completed user+assistant rounds
    last_active: datetime = field(default_factory=datetime.utcnow)


class SessionManager:

    def __init__(self) -> None:
        SQLDatabase.create_tables()
        self._sessions: Dict[str, Session] = {}

    def get_or_create_session(self, session_id: Optional[str], user_id: str) -> Session:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        if session_id:
            with SQLDatabase.session() as db:
                row = db.get(SessionModel, session_id)
                if row:
                    msgs = db.scalars(
                        select(MessageModel).where(MessageModel.session_id == session_id)
                        .order_by(MessageModel.timestamp)
                    ).all()
                    s = Session(
                        session_id=row.session_id,
                        user_id=row.user_id,
                        messages=[Message(m.role, m.content) for m in msgs],
                        summary=row.summary or "",
                        last_active=row.last_active,
                    )
                    self._sessions[session_id] = s
                    return s
        # Create new
        sid = str(uuid.uuid4())
        with SQLDatabase.session() as db:
            db.add(SessionModel(session_id=sid, user_id=user_id, summary="",
                                created_at=datetime.utcnow(), last_active=datetime.utcnow()))
        s = Session(session_id=sid, user_id=user_id)
        self._sessions[sid] = s
        logger.info("Created session %s", sid)
        return s

    def add_message(self, session_id: str, role: str, content: str) -> None:
        session = self._sessions.get(session_id)
        if not session:
            raise KeyError(f"Session '{session_id}' not found")
        with SQLDatabase.session() as db:
            db.add(MessageModel(session_id=session_id, role=role, content=content,
                                timestamp=datetime.utcnow()))
            row = db.get(SessionModel, session_id)
            if row:
                row.last_active = datetime.utcnow()
        session.messages.append(Message(role=role, content=content))
        # Count completed exchanges and summarise every _SUMMARISE_EVERY turns
        if role == "assistant":
            session.exchange_count += 1
            if session.exchange_count % _SUMMARISE_EVERY == 0:
                self._summarise_and_trim(session)

    def get_recent_history(self, session_id: str) -> List[Message]:
        """Last _RAW_TURNS_TO_KEEP messages — used for query rewriting and immediate context."""
        s = self._sessions.get(session_id)
        return s.messages[-_RAW_TURNS_TO_KEEP:] if s else []

    def get_summary(self, session_id: str) -> str:
        """Compressed older history — injected into the LLM prompt as conversation state."""
        s = self._sessions.get(session_id)
        return s.summary if s else ""

    def delete_session(self, session_id: str) -> bool:
        self._sessions.pop(session_id, None)
        with SQLDatabase.session() as db:
            row = db.get(SessionModel, session_id)
            if row is None:
                return False
            db.delete(row)
        return True

    def list_sessions(self, user_id: Optional[str] = None) -> List[Session]:
        with SQLDatabase.session() as db:
            stmt = select(SessionModel)
            if user_id:
                stmt = stmt.where(SessionModel.user_id == user_id)
            rows = db.scalars(stmt).all()
        return [
            self._sessions.get(r.session_id) or
            Session(session_id=r.session_id, user_id=r.user_id, summary=r.summary or "", last_active=r.last_active)
            for r in rows
        ]

    def _summarise_and_trim(self, session: Session) -> None:
        """Condense messages older than _RAW_TURNS_TO_KEEP into the rolling summary."""
        from llm.llm import llm_client
        from llm.prompts import prompts

        # Only summarise messages that will be dropped (older than the raw window)
        to_summarise = session.messages[:-_RAW_TURNS_TO_KEEP]
        if not to_summarise:
            return

        history = "\n".join(f"{m.role.capitalize()}: {m.content}" for m in to_summarise)
        prompt = (
            f"Previous summary:\n{session.summary}\n\nNew conversation:\n{history}\n\nUpdated Summary:"
            if session.summary else prompts.SUMMARIZATION.format(conversation=history)
        )
        try:
            session.summary = llm_client.generate(
                [{"role": "user", "content": prompt}], temperature=0.1, max_tokens=256
            )
            # Keep only the raw window in memory
            session.messages = session.messages[-_RAW_TURNS_TO_KEEP:]
            with SQLDatabase.session() as db:
                row = db.get(SessionModel, session.session_id)
                if row:
                    row.summary = session.summary
                all_msgs = db.scalars(
                    select(MessageModel).where(MessageModel.session_id == session.session_id)
                    .order_by(MessageModel.timestamp)
                ).all()
                for m in all_msgs[:-_RAW_TURNS_TO_KEEP]:
                    db.delete(m)
            logger.info("Summary updated for session %s (exchange #%d)",
                        session.session_id, session.exchange_count)
        except Exception as exc:
            logger.error("Summarisation failed: %s", exc)


session_manager = SessionManager()
