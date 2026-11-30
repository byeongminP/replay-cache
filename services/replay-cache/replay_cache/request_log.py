from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestLogEntry:
    ts_ms: int
    method: str
    path: str  # without the query string
    mode: str
    outcome: str  # HIT MISS COALESCED BYPASS REFRESH REPLAY_MISS REJECTED ERROR
    status: int
    key: str | None
    latency_ms: float


class RequestLog:
    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._entries: deque[RequestLogEntry] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def append(self, entry: RequestLogEntry) -> None:
        with self._lock:
            self._entries.append(entry)

    def snapshot(self, limit: int | None = None) -> list[RequestLogEntry]:
        """Newest first."""
        with self._lock:
            items = list(self._entries)
        items.reverse()
        return items if limit is None else items[: max(0, limit)]
