from __future__ import annotations

import os
from pathlib import Path

import pytest

from support import T0, FakeClock, make_put

pytestmark = pytest.mark.primitives


def _write(path: Path, records, *, raw: bytes | None = None) -> None:
    from replay_cache.wal import WriteAheadLog

    wal = WriteAheadLog(path)
    wal.scan()
    for record in records:
        wal.append(record, sync=False)
    wal.close()
    if raw is not None:
        with open(path, "ab") as f:
            f.write(raw)


def _source(path: Path, clock=None):
    from replay_cache.fixture import FixtureSource

    return FixtureSource(path, clock or FakeClock(T0))


def _put(key: str, expires_at_ms: int = T0 + 10**9):
    return make_put(key, created_at_ms=T0, expires_at_ms=expires_at_ms)


def test_entries_are_the_live_ones_in_lru_order(tmp_path):
    from replay_cache.records import DeleteRecord, TouchRecord

    path = tmp_path / "f.wal"
    _write(path, [_put("a"), _put("b"), _put("c"), _put("gone"), DeleteRecord("gone", T0), TouchRecord("a", T0 + 1)])
    assert [e.key for e in _source(path).entries()] == ["b", "c", "a"]


def test_expired_entries_are_filtered_at_call_time(tmp_path):
    path = tmp_path / "f.wal"
    _write(path, [_put("short", expires_at_ms=T0 + 100), _put("long")])
    clock = FakeClock(T0)
    source = _source(path, clock)
    assert [e.key for e in source.entries()] == ["short", "long"]
    clock.advance(100)
    assert [e.key for e in source.entries()] == ["long"]


def test_the_file_is_parsed_again_only_when_it_changes(tmp_path, monkeypatch):
    import replay_cache.fixture as fixture

    path = tmp_path / "f.wal"
    _write(path, [_put("a")])
    source = _source(path)
    reads: list[Path] = []
    real = fixture.read_records
    monkeypatch.setattr(fixture, "read_records", lambda p: reads.append(p) or real(p))
    source.entries()
    source.entries()
    assert len(reads) == 1
    _write(path, [_put("b")])
    assert [e.key for e in source.entries()] == ["a", "b"]
    assert len(reads) == 2


def test_a_missing_file_is_fixture_missing_and_is_not_created(tmp_path):
    from replay_cache.fixture import FixtureError

    with pytest.raises(FixtureError) as exc:
        _source(tmp_path / "nope.wal").entries()
    assert exc.value.code == "fixture_missing"
    assert not (tmp_path / "nope.wal").exists()


def test_a_corrupt_file_is_fixture_unreadable(tmp_path):
    from replay_cache.fixture import FixtureError

    path = tmp_path / "f.wal"
    _write(path, [_put("a"), _put("b")])
    data = bytearray(path.read_bytes())
    data[12] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(FixtureError) as exc:
        _source(path).entries()
    assert exc.value.code == "fixture_unreadable"


def test_the_fixture_file_is_never_modified_even_with_a_torn_tail(tmp_path):
    path = tmp_path / "f.wal"
    _write(path, [_put("a")], raw=b"\x00\x00\x00\x09partial")
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    os.chmod(path, 0o444)
    assert [e.key for e in _source(path).entries()] == ["a"]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
