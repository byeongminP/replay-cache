"""A whole frame is flushed to the OS per append, so kill -9 cannot lose it; fsync only when sync=True.
Not thread-safe: CacheEngine serialises calls. Calls os.fsync via ``os`` so tests can monkeypatch it."""

from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Sequence

from .models import CompactionResult
from .records import PutRecord, WALRecord, decode_record, encode_record

_HEADER = struct.Struct(">II")  # payload length, crc32(payload)


class WALCorruptionError(Exception):
    """Bad frame followed by more data: damaged mid-file, not a torn tail."""


@dataclass(frozen=True)
class WALScan:
    records: list[WALRecord]  # decoded, in file order
    valid_bytes: int  # file size after any tail truncation
    truncated_bytes: int  # bytes cut off the tail (0 if the log was clean)


def _frame(payload: bytes) -> bytes:
    return _HEADER.pack(len(payload), zlib.crc32(payload)) + payload


def _fsync_dir(directory: Path) -> None:
    """Makes a create/rename inside ``directory`` durable."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def decode_frames(data: bytes) -> tuple[list[WALRecord], int]:
    """Decodes frames from the start. Returns the records and the offset where the valid data ends: an incomplete or
    bad-CRC last frame is a torn tail and is left out; damage followed by more data raises."""
    records: list[WALRecord] = []
    pos = 0
    while pos < len(data):
        if len(data) - pos < _HEADER.size:
            break  # torn header
        length, crc = _HEADER.unpack_from(data, pos)
        end = pos + _HEADER.size + length
        if end > len(data):
            break  # torn payload
        payload = data[pos + _HEADER.size : end]
        if zlib.crc32(payload) != crc:
            if end == len(data):
                break  # bad CRC on the last frame
            raise WALCorruptionError(f"bad CRC at offset {pos} with {len(data) - end} bytes after it")
        try:
            records.append(decode_record(payload))
        except ValueError as exc:
            # A checksummed frame cannot be a torn write, so truncating it would silently lose data.
            raise WALCorruptionError(f"undecodable record at offset {pos}: {exc}") from exc
        pos = end
    return records, pos


def read_records(path: Path) -> list[WALRecord]:
    """Read-only: never creates, truncates or opens the file for writing."""
    return decode_frames(Path(path).read_bytes())[0]


class WriteAheadLog:
    def __init__(self, path: Path) -> None:
        """The file is opened in ``scan``, which must run before ``append``."""
        self._path = Path(path)
        self._fh: BinaryIO | None = None

    def scan(self) -> WALScan:
        """Truncates a torn tail (incomplete or bad-CRC last frame). Mid-file corruption raises and leaves the file untouched."""
        self.close()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.touch()
            _fsync_dir(self._path.parent)

        data = self._path.read_bytes()
        records, pos = decode_frames(data)

        truncated = len(data) - pos
        if truncated:
            with open(self._path, "r+b") as f:
                f.truncate(pos)
                f.flush()
                os.fsync(f.fileno())
        self._fh = open(self._path, "ab")
        return WALScan(records=records, valid_bytes=pos, truncated_bytes=truncated)

    def append(self, record: WALRecord, *, sync: bool) -> None:
        fh = self._require_open()
        fh.write(_frame(encode_record(record)))
        fh.flush()
        if sync:
            os.fsync(fh.fileno())

    def compact(self, live: Sequence[PutRecord]) -> CompactionResult:
        """Temp file + os.replace + dir fsync: a crash leaves the old or the new log, never a mix."""
        fh = self._require_open()
        bytes_before = self.size_bytes()
        tmp = Path(str(self._path) + ".compact.tmp")
        bytes_after = 0
        try:
            with open(tmp, "wb") as f:
                for record in live:
                    frame = _frame(encode_record(record))
                    f.write(frame)
                    bytes_after += len(frame)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        _fsync_dir(self._path.parent)
        fh.close()
        self._fh = open(self._path, "ab")
        return CompactionResult(bytes_before=bytes_before, bytes_after=bytes_after, entries_written=len(live))

    def size_bytes(self) -> int:
        try:
            return self._path.stat().st_size
        except FileNotFoundError:
            return 0

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def _require_open(self) -> BinaryIO:
        if self._fh is None:
            raise RuntimeError("WAL is not open: call scan() first")
        return self._fh
