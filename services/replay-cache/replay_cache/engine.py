from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .lru import LRUCache
from .models import (
    CacheEntry,
    CompactionResult,
    EngineStats,
    EntryView,
    HttpResponse,
    Outcome,
    RecoveryReport,
)
from .records import DeleteRecord, PutRecord, TouchRecord, WALRecord
from .wal import WriteAheadLog


def replay_records(records: Sequence[WALRecord], capacity: int) -> LRUCache:
    """Rebuilds the cache a log describes. Expiry is the caller's business."""
    lru = LRUCache(capacity)
    for record in records:
        if isinstance(record, PutRecord):
            lru.put(record.entry)
        elif isinstance(record, TouchRecord):
            lru.touch(record.key, record.ts_ms)  # live when it was logged, so replay at that time
        else:
            lru.delete(record.key)
    return lru


@dataclass
class _Flight:
    done: threading.Event = field(default_factory=threading.Event)
    response: HttpResponse | None = None
    error: BaseException | None = None


class CacheEngine:
    def __init__(self, *, capacity: int, wal: WriteAheadLog | None, clock: Callable[[], int]) -> None:
        self._lru = LRUCache(capacity)
        self._wal = wal
        self._clock = clock
        self._lock = threading.Lock()  # guards LRU, in-flight map, counters and WAL appends
        self._inflight: dict[str, _Flight] = {}
        self._hits = 0
        self._misses = 0
        self._coalesced = 0
        self._evictions = 0
        self._expirations = 0

    def recover(self) -> RecoveryReport:
        if self._wal is None:
            return RecoveryReport(wal_records=0, entries_restored=0, expired_dropped=0, truncated_bytes=0)
        with self._lock:
            scan = self._wal.scan()
            lru = replay_records(scan.records, self._lru.capacity)
            now = self._clock()
            expired_keys = [e.key for e in lru.entries_lru_to_mru() if e.expires_at_ms <= now]
            for key in expired_keys:
                # logged so a later replay of this log frees the same slot
                self._wal.append(DeleteRecord(key=key, ts_ms=now), sync=False)
                lru.delete(key)
            expired = len(expired_keys)
            self._lru = lru
            return RecoveryReport(
                wal_records=len(scan.records),
                entries_restored=len(lru),
                expired_dropped=expired,
                truncated_bytes=scan.truncated_bytes,
            )

    def peek(self, key: str) -> CacheEntry | None:
        """Read-only so replay-mode hits leave memory and the WAL untouched."""
        with self._lock:
            return self._lru.peek(key, self._clock())

    def get_or_load(
        self, key: str, loader: Callable[[], HttpResponse], *, ttl_ms: int
    ) -> tuple[HttpResponse, Outcome]:
        with self._lock:
            entry = self._lookup_locked(key)
            if entry is not None:
                self._hits += 1
                return entry.response, Outcome.HIT
            flight = self._inflight.get(key)
            leader = flight is None
            if leader:
                flight = self._inflight[key] = _Flight()
                self._misses += 1
            else:
                self._coalesced += 1

        if not leader:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            return flight.response, Outcome.COALESCED

        try:
            response = loader()  # outside the lock: a slow upstream must not block other keys
            with self._lock:
                try:
                    if response.status == 200:
                        self._store_locked(key, response, ttl_ms)
                finally:
                    # same lock hold as the store: a late caller sees a hit or the flight, never a gap
                    if self._inflight.get(key) is flight:
                        del self._inflight[key]
            flight.response = response
            return response, Outcome.MISS
        except BaseException as exc:  # BaseException so waiters can never hang on an aborted leader
            flight.error = exc
            with self._lock:
                # only our own flight: if the store step failed after removing it, a new leader may own the key
                if self._inflight.get(key) is flight:
                    del self._inflight[key]
            raise
        finally:
            flight.done.set()

    def store(self, key: str, response: HttpResponse, *, ttl_ms: int) -> bool:
        if response.status != 200:
            return False
        with self._lock:
            self._store_locked(key, response, ttl_ms)
        return True

    def delete(self, key: str) -> bool:
        with self._lock:
            if key not in self._lru:
                return False
            if self._wal is not None:
                self._wal.append(DeleteRecord(key=key, ts_ms=self._clock()), sync=True)
            self._lru.delete(key)
            return True

    def compact(self) -> CompactionResult:
        if self._wal is None:
            return CompactionResult(bytes_before=0, bytes_after=0, entries_written=0)
        with self._lock:
            return self._wal.compact([PutRecord(entry) for entry in self._lru.entries_lru_to_mru()])

    def clear(self) -> int:
        """Evict every entry and return how many there were.

        The log is rewritten empty first, so a restart does not bring them back. Counters are cumulative and are
        left alone; loads already in flight finish and store as usual.
        """
        with self._lock:
            keys = [entry.key for entry in self._lru.entries_lru_to_mru()]
            if self._wal is not None:
                self._wal.compact([])
            for key in keys:
                self._lru.delete(key)
            return len(keys)

    def replace_all(self, entries: Sequence[CacheEntry]) -> int:
        """Make the cache hold exactly ``entries`` (LRU first) and return how many fit; the oldest are dropped if there
        are more than the capacity. The log is rewritten first, so a failure leaves memory as it was and a restart
        brings back the new contents. Counters are left alone."""
        with self._lock:
            lru = LRUCache(self._lru.capacity)
            for entry in entries:
                lru.put(entry)
            if self._wal is not None:
                self._wal.compact([PutRecord(entry) for entry in lru.entries_lru_to_mru()])
            self._lru = lru
            return len(lru)

    def snapshot(self) -> list[EntryView]:
        with self._lock:
            now = self._clock()
            return [
                EntryView(
                    key=entry.key,
                    created_at_ms=entry.created_at_ms,
                    expires_at_ms=entry.expires_at_ms,
                    ttl_remaining_ms=max(0, entry.expires_at_ms - now),
                    size_bytes=len(entry.response.body),
                )
                for entry in reversed(self._lru.entries_lru_to_mru())
            ]

    def stats(self) -> EngineStats:
        with self._lock:
            return EngineStats(
                size=len(self._lru),
                capacity=self._lru.capacity,
                hits=self._hits,
                misses=self._misses,
                coalesced=self._coalesced,
                evictions=self._evictions,
                expirations=self._expirations,
                inflight=len(self._inflight),
                wal_bytes=self._wal.size_bytes() if self._wal is not None else 0,
            )

    def check_invariants(self) -> None:
        with self._lock:
            self._lru.check_invariants()
            if self._inflight:
                raise AssertionError(f"in-flight map is not empty: {sorted(self._inflight)}")

    def close(self) -> None:
        with self._lock:
            if self._wal is not None:
                self._wal.close()

    def _lookup_locked(self, key: str) -> CacheEntry | None:
        now = self._clock()
        entry = self._lru.peek(key, now)
        if entry is None:
            if key in self._lru:
                if self._wal is not None:  # logged: replay would otherwise keep the dead entry and evict a live one
                    self._wal.append(DeleteRecord(key=key, ts_ms=now), sync=False)
                self._lru.delete(key)
                self._expirations += 1
            return None
        if self._wal is not None:
            self._wal.append(TouchRecord(key=key, ts_ms=now), sync=False)
        self._lru.touch(key, now)
        return entry

    def _store_locked(self, key: str, response: HttpResponse, ttl_ms: int) -> None:
        now = self._clock()
        entry = CacheEntry(key=key, response=response, created_at_ms=now, expires_at_ms=now + ttl_ms)
        if self._wal is not None:  # log first: a failed append leaves memory untouched
            self._wal.append(PutRecord(entry), sync=True)
        self._evictions += len(self._lru.put(entry))  # evictions are not logged: replay evicts the same keys
