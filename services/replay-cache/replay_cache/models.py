from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Mapping


def now_ms() -> int:
    """Wall-clock, not monotonic: values are persisted in the WAL."""
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class HttpResponse:
    """Header names are lowercase."""

    status: int
    headers: Mapping[str, str]
    body: bytes


@dataclass(frozen=True)
class CacheEntry:
    """``response.status`` is always 200."""

    key: str
    response: HttpResponse
    created_at_ms: int
    expires_at_ms: int


class Outcome(str, Enum):
    HIT = "HIT"
    MISS = "MISS"
    COALESCED = "COALESCED"

    def __str__(self) -> str:  # header values must read "HIT", not "Outcome.HIT"
        return self.value


@dataclass(frozen=True)
class EntryView:
    key: str
    created_at_ms: int
    expires_at_ms: int
    ttl_remaining_ms: int
    size_bytes: int


@dataclass(frozen=True)
class EngineStats:
    size: int
    capacity: int
    hits: int
    misses: int
    coalesced: int
    evictions: int
    expirations: int
    inflight: int
    wal_bytes: int


@dataclass(frozen=True)
class RecoveryReport:
    wal_records: int
    entries_restored: int
    expired_dropped: int
    truncated_bytes: int


@dataclass(frozen=True)
class CompactionResult:
    bytes_before: int
    bytes_after: int
    entries_written: int
