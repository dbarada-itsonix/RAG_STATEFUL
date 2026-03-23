"""Background / scheduled jobs.

Run with::

    python -m jobs.cronjobs

Or integrate with APScheduler / Celery for production scheduling.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from core.logger import get_logger
from session.session_manager import session_manager

logger = get_logger(__name__)


def cleanup_stale_sessions(max_idle_hours: int = 24) -> int:
    """Remove sessions that have been idle for more than *max_idle_hours*.

    Returns the number of sessions removed.
    """
    cutoff = datetime.utcnow() - timedelta(hours=max_idle_hours)
    to_delete = [
        s.session_id
        for s in session_manager.list_sessions()
        if s.last_active < cutoff
    ]
    for sid in to_delete:
        session_manager.delete_session(sid)

    if to_delete:
        logger.info("Cleaned up %d stale session(s)", len(to_delete))
    else:
        logger.info("No stale sessions to clean up")

    return len(to_delete)


if __name__ == "__main__":  # pragma: no cover
    removed = cleanup_stale_sessions()
    print(f"Removed {removed} stale session(s)")

