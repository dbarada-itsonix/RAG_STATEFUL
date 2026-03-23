"""Shared utility helpers."""
from __future__ import annotations

import time
from typing import Generator, List, TypeVar

T = TypeVar("T")


def batched(items: List[T], size: int) -> Generator[List[T], None, None]:
    """Yield successive fixed-size batches from *items*."""
    for i in range(0, len(items), size):
        yield items[i : i + size]


def truncate(text: str, max_chars: int = 300) -> str:
    """Truncate *text* for logging displays."""
    return text[:max_chars] + "..." if len(text) > max_chars else text


def elapsed(start: float) -> str:
    """Human-readable elapsed time since *start* (from ``time.time()``)."""
    secs = time.time() - start
    return f"{secs:.2f}s"

