from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from support import crc32_of, make_put, read_frames

pytestmark = pytest.mark.primitives


def _wal(path: Path):
    from replay_cache.wal import WriteAheadLog

    return WriteAheadLog(path)


def _open(path: Path):
    wal = _wal(path)
    scan = wal.scan()
    return wal, scan


def _touch(key: str = "a", ts: int = 5):
    from replay_cache.records import TouchRecord

    return TouchRecord(key=key, ts_ms=ts)


def _delete(key: str = "a", ts: int = 6):
    from replay_cache.records import DeleteRecord

    return DeleteRecord(key=key, ts_ms=ts)


def _build_log(path: Path, records) -> bytes:
    wal, _ = _open(path)
    for rec in records:
        wal.append(rec, sync=True)
    wal.close()
    return path.read_bytes()


def _rescan(path: Path):
    wal = _wal(path)
    try:
        return wal.scan()
    finally:
        wal.close()


def test_frame_layout_round_trip_matches_documented_layout(tmp_path):
    from replay_cache.records import decode_record, encode_record

    path = tmp_path / "wal.log"
    records = [make_put("a", body=b"hello"), _touch("a", 11), _delete("a", 12), make_put("b", body=b"\x00\x01\xff")]
    wal, scan = _open(path)
    assert scan.records == [] and scan.valid_bytes == 0 and scan.truncated_bytes == 0
    for i, rec in enumerate(records):
        wal.append(rec, sync=bool(i % 2))
    size = wal.size_bytes()
    wal.close()

    data = path.read_bytes()
    assert len(data) == size
    frames = read_frames(data)
    assert len(frames) == len(records)
    for frame, rec in zip(frames, records):
        assert struct.unpack(">I", data[frame.offset : frame.offset + 4])[0] == len(frame.payload), "length is u32 big-endian"
        assert struct.unpack(">I", data[frame.offset + 4 : frame.offset + 8])[0] == crc32_of(frame.payload), "crc32 is u32 big-endian"
        assert frame.payload == encode_record(rec)
        assert decode_record(frame.payload) == rec
        assert frame.length == 8 + len(frame.payload)


def test_scan_returns_records_in_append_order_with_valid_bytes(tmp_path):
    path = tmp_path / "wal.log"
    records = [make_put("a"), _touch("a"), make_put("b"), _delete("a")]
    data = _build_log(path, records)
    wal, scan = _open(path)
    try:
        assert scan.records == records
        assert scan.valid_bytes == len(data)
        assert scan.truncated_bytes == 0
        assert wal.size_bytes() == len(data)
        assert path.read_bytes() == data, "a clean scan must not modify the file"
    finally:
        wal.close()


def test_appends_survive_close_and_reopen_in_order(tmp_path):
    path = tmp_path / "wal.log"
    first = [make_put("a"), _touch("a")]
    second = [make_put("b"), _delete("a")]
    _build_log(path, first)
    wal, scan = _open(path)
    assert scan.records == first
    for rec in second:
        wal.append(rec, sync=False)
    wal.close()
    assert _rescan(path).records == first + second


def test_size_bytes_tracks_appends_exactly(tmp_path):
    path = tmp_path / "wal.log"
    wal, _ = _open(path)
    try:
        assert wal.size_bytes() == 0
        total = 0
        for rec in [make_put("a", body=b"x" * 10), _touch(), make_put("b", body=b"y" * 500)]:
            wal.append(rec, sync=False)
            frames = read_frames(path.read_bytes())
            total = sum(f.length for f in frames)
            assert wal.size_bytes() == total == path.stat().st_size
    finally:
        wal.close()


def test_large_and_binary_bodies_round_trip(tmp_path):
    path = tmp_path / "wal.log"
    big = make_put("big", body=bytes(range(256)) * 4096)
    uni = make_put("unicode-ключ-✓", body="héllo ✓".encode(), headers={"content-type": "text/plain; charset=utf-8", "x-é": "ü"})
    _build_log(path, [big, uni])
    scan = _rescan(path)
    assert scan.records == [big, uni]
    assert scan.truncated_bytes == 0


def test_scan_creates_missing_file_and_parent_directories(tmp_path):
    path = tmp_path / "does" / "not" / "exist" / "wal.log"
    assert not path.parent.exists()
    wal, scan = _open(path)
    try:
        assert path.is_file() and path.stat().st_size == 0
        assert (scan.records, scan.valid_bytes, scan.truncated_bytes) == ([], 0, 0)
        assert wal.size_bytes() == 0
        wal.append(make_put("a"), sync=True)
    finally:
        wal.close()
    assert _rescan(path).records == [make_put("a")]


def test_scan_of_empty_existing_file(tmp_path):
    path = tmp_path / "wal.log"
    path.write_bytes(b"")
    scan = _rescan(path)
    assert (scan.records, scan.valid_bytes, scan.truncated_bytes) == ([], 0, 0)


def _assert_healed(path: Path, expected, good_len: int, torn_len: int, context: str) -> None:
    wal = _wal(path)
    try:
        scan = wal.scan()
        assert scan.records == expected, context
        assert scan.valid_bytes == good_len, context
        assert scan.truncated_bytes == torn_len, context
        assert path.stat().st_size == good_len, f"{context}: file must be truncated to the last good offset"
        assert wal.size_bytes() == good_len, context
        extra = make_put("after-heal", body=b"post-crash")
        wal.append(extra, sync=True)
    finally:
        wal.close()
    again = _rescan(path)
    assert again.records == expected + [extra], context
    assert again.truncated_bytes == 0, context


def _base_records(last):
    return [make_put("a", body=b"A" * 40), make_put("b", body=b"B" * 90), last]


@pytest.mark.parametrize("last_kind", ["put", "touch"])
def test_every_truncation_length_of_the_last_frame_is_healed(tmp_path, last_kind):
    last = make_put("c", body=b"C" * 120) if last_kind == "put" else _touch("b", 77)
    records = _base_records(last)
    data = _build_log(tmp_path / "ref.log", records)
    frames = read_frames(data)
    last_frame = frames[-1]
    for cut in range(1, last_frame.length + 1):
        path = tmp_path / f"cut{cut}.log"
        path.write_bytes(data[: len(data) - cut])
        if cut == last_frame.length:  # whole frame removed: a clean log of the first two records
            _assert_healed(path, records[:2], last_frame.offset, 0, f"cut={cut} (whole frame)")
        else:
            torn = last_frame.length - cut
            _assert_healed(path, records[:2], last_frame.offset, torn, f"cut={cut}")


def test_short_header_tail_is_truncated(tmp_path):
    records = _base_records(make_put("c"))
    data = _build_log(tmp_path / "ref.log", records)
    good = data[: read_frames(data)[-1].offset]
    path = tmp_path / "short-header.log"
    path.write_bytes(good + b"\x00\x00\x00")  # 3 stray bytes < 8-byte header
    _assert_healed(path, records[:2], len(good), 3, "short header")


def test_short_payload_tail_is_truncated(tmp_path):
    records = _base_records(make_put("c"))
    data = _build_log(tmp_path / "ref.log", records)
    good = data[: read_frames(data)[-1].offset]
    path = tmp_path / "short-payload.log"
    junk = struct.pack(">II", 500, 0) + b"x" * 10
    path.write_bytes(good + junk)
    _assert_healed(path, records[:2], len(good), len(junk), "short payload")


def test_absurd_length_in_tail_header_is_truncated_not_allocated(tmp_path):
    records = _base_records(make_put("c"))
    data = _build_log(tmp_path / "ref.log", records)
    good = data[: read_frames(data)[-1].offset]
    path = tmp_path / "huge-length.log"
    junk = struct.pack(">II", 0xFFFFFFFF, 0) + b"xyz"
    path.write_bytes(good + junk)
    _assert_healed(path, records[:2], len(good), len(junk), "huge length")


def test_bad_tail_crc_is_truncated(tmp_path):
    records = _base_records(make_put("c", body=b"C" * 50))
    data = _build_log(tmp_path / "ref.log", records)
    last = read_frames(data)[-1]
    corrupted = bytearray(data)
    corrupted[last.offset + 4] ^= 0xFF
    path = tmp_path / "bad-crc.log"
    path.write_bytes(bytes(corrupted))
    _assert_healed(path, records[:2], last.offset, last.length, "bad crc")


def test_every_bit_flip_in_last_frame_crc_or_payload_is_healed(tmp_path):
    records = _base_records(make_put("c", body=b"C" * 20))
    data = _build_log(tmp_path / "ref.log", records)
    last = read_frames(data)[-1]
    positions = list(range(last.offset + 4, last.offset + last.length))
    assert len(positions) == 4 + len(last.payload)
    for pos in positions:
        for bit in (0, 7):
            corrupted = bytearray(data)
            corrupted[pos] ^= 1 << bit
            path = tmp_path / f"flip-{pos}-{bit}.log"
            path.write_bytes(bytes(corrupted))
            _assert_healed(path, records[:2], last.offset, last.length, f"flip byte {pos - last.offset} bit {bit}")


def test_torn_only_frame_truncates_to_empty_log(tmp_path):
    data = _build_log(tmp_path / "ref.log", [make_put("only", body=b"z" * 64)])
    for cut in (1, 5, 8, 9, len(data) - 1):
        path = tmp_path / f"only-{cut}.log"
        path.write_bytes(data[: len(data) - cut])
        _assert_healed(path, [], 0, len(data) - cut, f"only frame, cut={cut}")


def test_healing_is_idempotent_and_reported_once(tmp_path):
    records = _base_records(make_put("c"))
    data = _build_log(tmp_path / "ref.log", records)
    path = tmp_path / "torn.log"
    path.write_bytes(data[:-3])
    first = _rescan(path)
    second = _rescan(path)
    assert first.truncated_bytes > 0
    assert second.truncated_bytes == 0
    assert second.records == first.records == records[:2]


@pytest.mark.parametrize("which, field", [(1, "payload"), (0, "payload"), (0, "crc"), (1, "crc")])
def test_mid_file_corruption_raises_and_leaves_file_untouched(tmp_path, which, field):
    from replay_cache.wal import WALCorruptionError

    records = [make_put("a", body=b"A" * 30), make_put("b", body=b"B" * 30), make_put("c", body=b"C" * 30)]
    data = _build_log(tmp_path / "ref.log", records)
    frame = read_frames(data)[which]
    pos = frame.offset + (4 if field == "crc" else 8 + len(frame.payload) // 2)
    corrupted = bytearray(data)
    corrupted[pos] ^= 0x01
    path = tmp_path / "corrupt.log"
    path.write_bytes(bytes(corrupted))
    wal = _wal(path)
    try:
        with pytest.raises(WALCorruptionError):
            wal.scan()
    finally:
        wal.close()
    assert path.read_bytes() == bytes(corrupted), "mid-file corruption must never be repaired or truncated"


def test_bad_frame_followed_by_a_valid_frame_is_corruption_not_a_torn_tail(tmp_path):
    from replay_cache.wal import WALCorruptionError

    records = [make_put("a"), make_put("b")]
    data = _build_log(tmp_path / "ref.log", records)
    first = read_frames(data)[0]
    corrupted = bytearray(data)
    corrupted[first.offset + 8] ^= 0x80
    path = tmp_path / "corrupt.log"
    path.write_bytes(bytes(corrupted))
    with pytest.raises(WALCorruptionError):
        _rescan(path)
    assert path.read_bytes() == bytes(corrupted)


def test_wal_corruption_error_is_an_exception_type():
    from replay_cache.wal import WALCorruptionError

    assert issubclass(WALCorruptionError, Exception)


def test_compact_keeps_exactly_the_given_puts_in_order_and_shrinks(tmp_path):
    from replay_cache.models import CompactionResult
    from replay_cache.records import encode_record

    path = tmp_path / "wal.log"
    wal, _ = _open(path)
    try:
        puts = {k: make_put(k, body=k.encode() * 200) for k in "abcdef"}
        for k in "abcdef":
            wal.append(puts[k], sync=True)
        for _ in range(20):
            wal.append(_touch("a"), sync=False)
        wal.append(_delete("b"), sync=True)
        before = wal.size_bytes()
        live = [puts["a"], puts["f"], puts["c"]]
        result = wal.compact(live)
        expected_size = sum(8 + len(encode_record(r)) for r in live)
        assert isinstance(result, CompactionResult)
        assert result.bytes_before == before
        assert result.bytes_after == expected_size
        assert result.entries_written == 3
        assert result.bytes_after < result.bytes_before
        assert wal.size_bytes() == expected_size == path.stat().st_size

        assert not Path(str(path) + ".compact.tmp").exists(), "temp file must be gone after compaction"
        assert sorted(os.listdir(tmp_path)) == ["wal.log"]

        extra = make_put("g", body=b"after-compact")
        wal.append(extra, sync=True)
    finally:
        wal.close()
    scan = _rescan(path)
    assert scan.records == live + [extra]
    assert scan.truncated_bytes == 0


def test_compact_with_nothing_live_empties_the_log_and_stays_appendable(tmp_path):
    path = tmp_path / "wal.log"
    wal, _ = _open(path)
    try:
        for k in "abc":
            wal.append(make_put(k), sync=True)
        result = wal.compact([])
        assert (result.bytes_after, result.entries_written) == (0, 0)
        assert result.bytes_before > 0
        assert path.stat().st_size == 0 and wal.size_bytes() == 0
        wal.append(make_put("z"), sync=True)
    finally:
        wal.close()
    assert _rescan(path).records == [make_put("z")]


def test_compact_twice_is_stable(tmp_path):
    path = tmp_path / "wal.log"
    wal, _ = _open(path)
    try:
        live = [make_put("a"), make_put("b")]
        for rec in live:
            wal.append(rec, sync=True)
        r1 = wal.compact(live)
        r2 = wal.compact(live)
        assert r1.bytes_after == r2.bytes_before == r2.bytes_after
    finally:
        wal.close()
    assert _rescan(path).records == live


@pytest.mark.parametrize("sync", [False, True])
def test_appended_record_is_visible_to_a_second_reader_immediately(tmp_path, sync):
    path = tmp_path / "wal.log"
    writer, _ = _open(path)
    try:
        for i in range(3):
            rec = make_put(f"k{i}")
            writer.append(rec, sync=sync)  # not closed, not flushed by the caller
            frames = read_frames(path.read_bytes())
            assert len(frames) == i + 1, "frame must be fully written to the OS before append returns"
        reader = _wal(path)
        try:
            scan = reader.scan()
        finally:
            reader.close()
        assert [r.entry.key for r in scan.records] == ["k0", "k1", "k2"]
        assert scan.truncated_bytes == 0
    finally:
        writer.close()


def test_fsync_only_when_sync_true(tmp_path, monkeypatch):
    path = tmp_path / "wal.log"
    wal, _ = _open(path)
    calls: list[int] = []
    real_fsync = os.fsync

    def counting_fsync(fd):
        calls.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", counting_fsync)
    try:
        for i in range(5):
            wal.append(make_put(f"nosync{i}"), sync=False)
        assert calls == [], "append(sync=False) must not fsync"
        wal.append(make_put("sync"), sync=True)
        assert len(calls) >= 1, "append(sync=True) must fsync"
    finally:
        wal.close()


def test_read_records_matches_scan_and_never_writes(tmp_path):
    from replay_cache.wal import read_records

    path = tmp_path / "fixture.wal"
    records = [make_put("a"), make_put("b"), _touch("a"), _delete("b")]
    _build_log(path, records)
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    os.chmod(path, 0o444)
    os.chmod(tmp_path, 0o555)  # read-only, like a :ro mount
    try:
        got = read_records(path)
    finally:
        os.chmod(tmp_path, 0o755)
    assert got == records
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_read_records_ignores_a_torn_tail_without_truncating_and_raises_on_mid_file_damage(tmp_path):
    from replay_cache.wal import WALCorruptionError, read_records

    path = tmp_path / "fixture.wal"
    data = _build_log(path, [make_put("a"), make_put("b")])
    path.write_bytes(data[:-3])  # torn last frame
    assert [r.entry.key for r in read_records(path)] == ["a"]
    assert path.read_bytes() == data[:-3], "the torn tail must be left in place"

    damaged = bytearray(data)
    damaged[12] ^= 0xFF  # inside the first frame, with more data after it
    path.write_bytes(bytes(damaged))
    with pytest.raises(WALCorruptionError):
        read_records(path)


def test_read_records_does_not_create_a_missing_file(tmp_path):
    from replay_cache.wal import read_records

    with pytest.raises(FileNotFoundError):
        read_records(tmp_path / "nope.wal")
    assert not (tmp_path / "nope.wal").exists()
