"""A recorded WAL that the control plane can load into the cache. Opened read-only: it may be a read-only mount."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from .engine import replay_records
from .models import CacheEntry
from .wal import WALCorruptionError, read_records


class FixtureError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class FixtureSource:
    def __init__(self, path: Path, clock: Callable[[], int]) -> None:
        self._path = Path(path)
        self._clock = clock
        self._stamp: tuple[int, int] | None = None
        self._entries: list[CacheEntry] = []

    def entries(self) -> list[CacheEntry]:
        """Live entries, LRU first. The file is parsed again only when its size or mtime changes."""
        try:
            st = self._path.stat()
            stamp = (st.st_mtime_ns, st.st_size)
            if stamp != self._stamp:
                records = read_records(self._path)
                lru = replay_records(records, max(1, len(records)))
                self._entries, self._stamp = lru.entries_lru_to_mru(), stamp
        except FileNotFoundError as exc:
            raise FixtureError("fixture_missing") from exc
        except (OSError, WALCorruptionError) as exc:
            raise FixtureError("fixture_unreadable") from exc
        now = self._clock()
        return [e for e in self._entries if e.expires_at_ms > now]
