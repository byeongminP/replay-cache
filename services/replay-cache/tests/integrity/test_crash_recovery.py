from __future__ import annotations

import json
import random
import signal
import struct
from pathlib import Path

import pytest

from support import (
    ADMIN,
    T0,
    FakeClock,
    ServiceProcess,
    engine_lookup,
    json_body,
    make_engine,
    make_response,
)

pytestmark = pytest.mark.primitives


def ok(body: bytes = b"payload"):
    return make_response(200, body)


class Cluster:
    """Booting again simulates a crash: nothing is closed cleanly."""

    def __init__(self, path: Path, clock: FakeClock):
        self.path = path
        self.clock = clock
        self.rigs: list = []

    def boot(self, capacity: int = 3):
        previous = self.rigs[-1] if self.rigs else None
        rig = make_engine(capacity, wal_path=self.path, clock=self.clock)
        self.rigs.append(rig)
        if previous is not None:  # release the abandoned file handle; the "dead" engine writes nothing more
            try:
                previous.wal.close()
            except Exception:  # noqa: BLE001
                pass
        return rig

    def close(self) -> None:
        if self.rigs:
            try:
                self.rigs[-1].engine.close()
            except Exception:  # noqa: BLE001
                pass


@pytest.fixture
def cluster(tmp_path):
    c = Cluster(tmp_path / "state" / "replay.wal", FakeClock(T0))
    yield c
    c.close()


def keys_of(rig) -> list[str]:
    return [v.key for v in rig.engine.snapshot()]


def test_fresh_wal_recovers_to_an_empty_engine(cluster):
    from replay_cache.models import RecoveryReport

    rig = cluster.boot(3)
    assert rig.report == RecoveryReport(wal_records=0, entries_restored=0, expired_dropped=0, truncated_bytes=0)
    assert rig.engine.snapshot() == []
    assert cluster.path.is_file()


def test_entries_order_and_remaining_ttl_survive_a_crash(cluster):
    r1 = cluster.boot(4)
    for k in "abc":
        r1.engine.store(k, ok(k.encode() * 5), ttl_ms=60_000)
        cluster.clock.advance(100)
    engine_lookup(r1.engine, "a")
    engine_lookup(r1.engine, "c")
    before = r1.engine.snapshot()
    assert [v.key for v in before] == ["c", "a", "b"]

    r2 = cluster.boot(4)
    assert r2.engine.snapshot() == before
    assert (r2.report.entries_restored, r2.report.expired_dropped, r2.report.truncated_bytes) == (3, 0, 0)
    assert r2.report.wal_records >= 3
    assert engine_lookup(r2.engine, "b").response.body == b"bbbbb"
    r2.engine.check_invariants()


def test_remaining_ttl_reflects_downtime(cluster):
    r1 = cluster.boot(4)
    r1.engine.store("a", ok(), ttl_ms=10_000)
    r1.engine.store("b", ok(), ttl_ms=20_000)
    before = {v.key: v for v in r1.engine.snapshot()}
    cluster.clock.advance(2_500)
    r2 = cluster.boot(4)
    after = {v.key: v for v in r2.engine.snapshot()}
    assert after.keys() == before.keys()
    for k in before:
        assert after[k].expires_at_ms == before[k].expires_at_ms
        assert after[k].created_at_ms == before[k].created_at_ms
        assert after[k].ttl_remaining_ms == before[k].ttl_remaining_ms - 2_500


def test_capacity_eviction_order_is_preserved(cluster):
    r1 = cluster.boot(3)
    for k in "abc":
        r1.engine.store(k, ok(k.encode()), ttl_ms=60_000)
    engine_lookup(r1.engine, "a")  # recency: a, c, b
    r1.engine.store("d", ok(b"d"), ttl_ms=60_000)
    assert keys_of(r1) == ["d", "a", "c"]

    r2 = cluster.boot(3)
    assert keys_of(r2) == ["d", "a", "c"]
    assert r2.engine.peek("b") is None
    assert len(r2.engine.snapshot()) == 3
    # the next eviction after recovery must pick the same victim as before the crash
    r2.engine.store("e", ok(b"e"), ttl_ms=60_000)
    assert keys_of(r2) == ["e", "d", "a"]


def test_eviction_through_get_or_load_is_preserved(cluster):
    r1 = cluster.boot(2)
    for k in ("x", "y", "z"):
        r1.engine.get_or_load(k, lambda k=k: ok(k.encode()), ttl_ms=60_000)
    assert keys_of(r1) == ["z", "y"]
    r2 = cluster.boot(2)
    assert keys_of(r2) == ["z", "y"]


def test_recovery_respects_a_smaller_capacity_by_keeping_the_most_recent(cluster):
    r1 = cluster.boot(4)
    for k in "abcd":
        r1.engine.store(k, ok(), ttl_ms=60_000)
    r2 = cluster.boot(2)
    assert keys_of(r2) == ["d", "c"]
    assert r2.engine.stats().size == 2
    r2.engine.check_invariants()


def test_expired_entries_are_dropped_on_recovery(cluster):
    r1 = cluster.boot(4)
    r1.engine.store("short", ok(b"s"), ttl_ms=1_000)
    r1.engine.store("long", ok(b"l"), ttl_ms=100_000)
    cluster.clock.advance(2_000)
    r2 = cluster.boot(4)
    assert keys_of(r2) == ["long"]
    assert r2.report.expired_dropped == 1
    assert r2.report.entries_restored == 1
    assert engine_lookup(r2.engine, "short") is None


def test_entry_expiring_exactly_at_restart_time_is_dropped(cluster):
    r1 = cluster.boot(4)
    r1.engine.store("edge", ok(), ttl_ms=1_000)
    cluster.clock.advance(1_000)
    r2 = cluster.boot(4)
    assert keys_of(r2) == []
    assert r2.report.expired_dropped == 1


def test_deleted_entries_stay_deleted(cluster):
    r1 = cluster.boot(4)
    r1.engine.store("a", ok(b"a"), ttl_ms=60_000)
    r1.engine.store("b", ok(b"b"), ttl_ms=60_000)
    assert r1.engine.delete("a") is True
    r2 = cluster.boot(4)
    assert keys_of(r2) == ["b"]
    assert engine_lookup(r2.engine, "a") is None
    assert r2.report.entries_restored == 1


def test_overwritten_entry_recovers_with_the_latest_value_and_expiry(cluster):
    r1 = cluster.boot(4)
    r1.engine.store("k", ok(b"v1"), ttl_ms=5_000)
    cluster.clock.advance(300)
    r1.engine.store("k", ok(b"v2"), ttl_ms=9_000)
    r2 = cluster.boot(4)
    entry = engine_lookup(r2.engine, "k")
    assert entry.response.body == b"v2"
    assert entry.created_at_ms == T0 + 300 and entry.expires_at_ms == T0 + 300 + 9_000
    assert len(r2.engine.snapshot()) == 1


def test_non_200_and_failed_loads_leave_no_trace_after_recovery(cluster):
    r1 = cluster.boot(4)
    r1.engine.get_or_load("bad", lambda: make_response(500, b"x"), ttl_ms=60_000)
    r1.engine.store("bad2", make_response(404, b"x"), ttl_ms=60_000)
    r1.engine.store("good", ok(b"g"), ttl_ms=60_000)
    r2 = cluster.boot(4)
    assert keys_of(r2) == ["good"]


def test_peek_lookups_are_not_persisted(cluster):
    r1 = cluster.boot(4)
    for k in "abc":
        r1.engine.store(k, ok(), ttl_ms=60_000)
    r1.engine.peek("a")
    assert keys_of(r1) == ["c", "b", "a"], "peek must not reorder"
    r2 = cluster.boot(4)
    assert keys_of(r2) == ["c", "b", "a"]


def test_torn_tail_junk_is_truncated_and_reported(cluster):
    r1 = cluster.boot(4)
    r1.engine.store("a", ok(b"a"), ttl_ms=60_000)
    r1.engine.store("b", ok(b"b"), ttl_ms=60_000)
    before = r1.engine.snapshot()
    good_size = cluster.path.stat().st_size
    junk = struct.pack(">II", 4096, 0xDEADBEEF) + b"half-written"
    with open(cluster.path, "ab") as fh:
        fh.write(junk)

    r2 = cluster.boot(4)
    assert r2.report.truncated_bytes == len(junk)
    assert r2.report.entries_restored == 2
    assert r2.engine.snapshot() == before
    assert cluster.path.stat().st_size == good_size

    r2.engine.store("c", ok(b"c"), ttl_ms=60_000)
    r3 = cluster.boot(4)
    assert keys_of(r3) == ["c", "b", "a"]
    assert r3.report.truncated_bytes == 0


def test_a_torn_last_record_loses_only_that_record(cluster):
    r1 = cluster.boot(4)
    r1.engine.store("a", ok(b"a"), ttl_ms=60_000)
    r1.engine.store("b", ok(b"b"), ttl_ms=60_000)
    size_before_c = cluster.path.stat().st_size
    r1.engine.store("c", ok(b"c" * 50), ttl_ms=60_000)
    frame_len = cluster.path.stat().st_size - size_before_c
    with open(cluster.path, "r+b") as fh:
        fh.truncate(size_before_c + frame_len - 5)

    r2 = cluster.boot(4)
    assert keys_of(r2) == ["b", "a"]
    assert r2.report.truncated_bytes == frame_len - 5
    assert engine_lookup(r2.engine, "c") is None


def test_compaction_preserves_state_across_a_crash(cluster):
    r1 = cluster.boot(4)
    for k in "abc":
        r1.engine.store(k, ok(k.encode()), ttl_ms=60_000)
    for _ in range(20):
        engine_lookup(r1.engine, "b")
    engine_lookup(r1.engine, "a")
    before = r1.engine.snapshot()
    result = r1.engine.compact()
    assert result.entries_written == 3
    assert r1.engine.snapshot() == before

    r2 = cluster.boot(4)
    assert r2.engine.snapshot() == before
    r2.engine.store("d", ok(b"d"), ttl_ms=60_000)
    r3 = cluster.boot(4)
    assert keys_of(r3) == ["d"] + [v.key for v in before]


def test_clear_survives_a_crash_and_later_stores_are_kept(cluster):
    r1 = cluster.boot(4)
    for k in "abc":
        r1.engine.store(k, ok(k.encode()), ttl_ms=60_000)
    engine_lookup(r1.engine, "a")
    assert r1.engine.clear() == 3

    r2 = cluster.boot(4)
    assert r2.engine.snapshot() == []
    assert r2.report.entries_restored == 0
    r2.engine.store("d", ok(b"d"), ttl_ms=60_000)

    r3 = cluster.boot(4)
    assert keys_of(r3) == ["d"]


def test_recovering_twice_without_writes_is_stable(cluster):
    r1 = cluster.boot(3)
    for k in "abc":
        r1.engine.store(k, ok(), ttl_ms=60_000)
    r2 = cluster.boot(3)
    snap = r2.engine.snapshot()
    r3 = cluster.boot(3)
    assert r3.engine.snapshot() == snap


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_randomized_operations_with_repeated_crashes_match_precrash_state(cluster, seed):
    rng = random.Random(seed)
    capacity = 5
    rig = cluster.boot(capacity)
    keys = [f"k{i}" for i in range(9)]
    crashes = 0
    for step in range(250):
        cluster.clock.advance(rng.randint(0, 100))
        op = rng.choice(["store", "load", "lookup", "lookup", "peek", "delete", "compact", "crash"])
        key = rng.choice(keys)
        ttl = rng.randint(1_000_000, 5_000_000)  # never expires within this test
        if op == "store":
            rig.engine.store(key, ok(f"v{step}".encode()), ttl_ms=ttl)
        elif op == "load":
            rig.engine.get_or_load(key, lambda step=step: ok(f"l{step}".encode()), ttl_ms=ttl)
        elif op == "lookup":
            engine_lookup(rig.engine, key)
        elif op == "peek":
            rig.engine.peek(key)
        elif op == "delete":
            rig.engine.delete(key)
        elif op == "compact":
            rig.engine.compact()
        else:
            before = rig.engine.snapshot()
            before_bodies = {v.key: rig.engine.peek(v.key).response.body for v in before}
            rig = cluster.boot(capacity)
            crashes += 1
            assert rig.engine.snapshot() == before, f"seed={seed} step={step}: recovery differs from pre-crash state"
            for k, body in before_bodies.items():
                assert rig.engine.peek(k).response.body == body
        rig.engine.check_invariants()
    rig = cluster.boot(capacity)
    rig.engine.check_invariants()
    assert crashes >= 1


PATH = "/v1beta/models/m:generateContent"


def _responder_factory():
    counter = {"n": 0}

    def responder(method, path, headers, body):
        counter["n"] += 1
        return 200, {"Content-Type": "application/json"}, json.dumps({"call": counter["n"], "path": path}).encode()

    return responder


def _ask(svc, i: int, mode: str | None = None):
    headers = {"x-goog-api-key": "recovery-test-key", "content-type": "application/json", "x-replay-ttl": "3600"}
    if mode:
        headers["x-replay-mode"] = mode
    body = json_body(contents=[{"parts": [{"text": f"prompt-{i}"}]}])
    return svc.call("POST", PATH, headers=headers, body=body)


def _lru(svc) -> list[dict]:
    result = svc.call("GET", "/__replay/lru")
    assert result.status == 200
    return result.json()["entries"]


def test_real_process_kill9_restart_restores_entries_order_ttl_and_replays(tmp_path, stub_upstream):
    stub = stub_upstream(_responder_factory())
    wal = tmp_path / "data" / "replay.wal"
    first = ServiceProcess(wal_path=wal, upstream_base=stub.url, output_path=tmp_path / "run1.log", capacity=3)
    keys: dict[int, str] = {}
    bodies: dict[int, bytes] = {}
    try:
        first.wait_ready()
        for i in range(3):
            r = _ask(first, i)
            assert r.status == 200 and r.headers["x-replay-cache"] == "MISS", r
            keys[i] = r.headers["x-replay-key"]
            bodies[i] = r.body
        hit = _ask(first, 0)
        assert hit.headers["x-replay-cache"] == "HIT" and hit.body == bodies[0]
        r3 = _ask(first, 3)  # evicts the LRU entry, prompt-1
        assert r3.headers["x-replay-cache"] == "MISS"
        keys[3], bodies[3] = r3.headers["x-replay-key"], r3.body
        assert stub.call_count == 4

        expected_order = [keys[3], keys[0], keys[2]]
        before = _lru(first)
        assert [e["key"] for e in before] == expected_order
        before_by_key = {e["key"]: e for e in before}

        crash = first.call("POST", "/__replay/crash", headers=ADMIN, body=b"")
        assert crash.status == 202 and crash.json() == {"status": "crashing"}
        assert first.wait_exit(timeout=15) == -signal.SIGKILL
    finally:
        first.stop()

    second = ServiceProcess(wal_path=wal, upstream_base=stub.url, output_path=tmp_path / "run2.log", capacity=3)
    try:
        second.wait_ready()
        after = _lru(second)
        assert [e["key"] for e in after] == expected_order, "recency order must survive kill -9"
        for e in after:
            prior = before_by_key[e["key"]]
            assert e["expires_at_ms"] == prior["expires_at_ms"]
            assert e["created_at_ms"] == prior["created_at_ms"]
            assert e["size_bytes"] == prior["size_bytes"]
            assert 0 < e["ttl_remaining_ms"] <= prior["ttl_remaining_ms"]
            assert prior["ttl_remaining_ms"] - e["ttl_remaining_ms"] < 120_000
        stats = second.call("GET", "/__replay/stats").json()
        assert (stats["size"], stats["capacity"]) == (3, 3)

        calls_before = stub.call_count
        for i in (3, 0, 2):
            r = _ask(second, i, mode="replay")
            assert r.status == 200, r
            assert r.headers["x-replay-cache"] == "HIT"
            assert r.headers["x-replay-key"] == keys[i]
            assert r.body == bodies[i]
        evicted = _ask(second, 1, mode="replay")
        assert evicted.status == 412
        assert evicted.headers["x-replay-cache"] == "REPLAY_MISS"
        assert evicted.json()["error"] == "replay_miss"
        assert stub.call_count == calls_before == 4, "replay mode must never call the upstream"

        report_lines = [ln for ln in second.output().splitlines() if ln.strip().startswith("{") and "entries_restored" in ln]
        assert report_lines, f"RecoveryReport JSON line missing from stdout:\n{second.output()}"
        report = json.loads(report_lines[0])
        assert report["entries_restored"] == 3 and report["truncated_bytes"] == 0
        assert report["expired_dropped"] == 0
    finally:
        second.stop()


def test_real_process_crash_route_is_refused_when_disabled(tmp_path, stub_upstream):
    stub = stub_upstream()
    svc = ServiceProcess(
        wal_path=tmp_path / "replay.wal", upstream_base=stub.url, output_path=tmp_path / "run.log", allow_crash=False
    )
    try:
        svc.wait_ready()
        r = svc.call("POST", "/__replay/crash", headers=ADMIN, body=b"")
        assert r.status == 403 and r.json() == {"error": "crash_disabled"}
        assert svc.call("GET", "/__replay/health").status == 200
        assert svc.proc.poll() is None, "the process must survive a refused crash request"
    finally:
        svc.stop()


def test_real_process_sigterm_shuts_down_cleanly_and_state_survives(tmp_path, stub_upstream):
    stub = stub_upstream(_responder_factory())
    wal = tmp_path / "replay.wal"
    first = ServiceProcess(wal_path=wal, upstream_base=stub.url, output_path=tmp_path / "run1.log", capacity=3)
    try:
        first.wait_ready()
        r = _ask(first, 0)
        assert r.status == 200
        key = r.headers["x-replay-key"]
        first.proc.send_signal(signal.SIGTERM)
        assert first.wait_exit(timeout=15) == 0, f"SIGTERM must trigger a clean shutdown; output:\n{first.output()}"
    finally:
        first.stop()

    second = ServiceProcess(wal_path=wal, upstream_base=stub.url, output_path=tmp_path / "run2.log", capacity=3)
    try:
        second.wait_ready()
        assert [e["key"] for e in _lru(second)] == [key]
        replay = _ask(second, 0, mode="replay")
        assert replay.status == 200 and replay.headers["x-replay-cache"] == "HIT"
        assert stub.call_count == 1
    finally:
        second.stop()


def test_replace_all_survives_a_crash_and_later_stores_are_kept(cluster):
    from support import make_entry

    r1 = cluster.boot(4)
    r1.engine.store("old", ok(), ttl_ms=60_000)
    r1.engine.replace_all([make_entry(k, created_at_ms=T0, expires_at_ms=T0 + 60_000) for k in "ab"])

    r2 = cluster.boot(4)
    assert keys_of(r2) == ["b", "a"]
    assert r2.report.entries_restored == 2
    r2.engine.store("c", ok(b"c"), ttl_ms=60_000)

    r3 = cluster.boot(4)
    assert keys_of(r3) == ["c", "b", "a"]


def test_real_process_loads_the_fixture_over_http_and_it_survives_kill_9(tmp_path, stub_upstream):
    import time

    from replay_cache.wal import WriteAheadLog
    from support import make_put

    now_ms = int(time.time() * 1000)
    fixture = tmp_path / "fixtures" / "replay.wal"
    wal = WriteAheadLog(fixture)
    wal.scan()
    for key in ("k1", "k2", "k3"):
        wal.append(make_put(key, created_at_ms=now_ms, expires_at_ms=now_ms + 3_600_000), sync=False)
    wal.close()
    fixture_bytes = fixture.read_bytes()
    env = {"REPLAY_FIXTURE_PATH": str(fixture)}
    stub = stub_upstream()
    svc = ServiceProcess(
        wal_path=tmp_path / "replay.wal", upstream_base=stub.url, output_path=tmp_path / "run1.log", extra_env=env,
        capacity=8,
    )  # fmt: skip
    try:
        svc.wait_ready()
        assert svc.call("GET", "/__replay/fixture").json() == {"configured": True, "available": 3, "present": 0}
        assert svc.call("POST", "/__replay/fixture", body=b"").status == 401
        loaded = svc.call("POST", "/__replay/fixture", headers=ADMIN, body=b"")
        assert loaded.status == 200 and loaded.json() == {"loaded": 3}
        assert svc.call("GET", "/__replay/fixture").json() == {"configured": True, "available": 3, "present": 3}
        assert svc.call("POST", "/__replay/clear", headers=ADMIN, body=b"").json() == {"evicted": 3}
        assert svc.call("GET", "/__replay/fixture").json()["present"] == 0
        assert svc.call("POST", "/__replay/fixture", headers=ADMIN, body=b"").json() == {"loaded": 3}
        svc.proc.kill()
        svc.wait_exit()
    finally:
        svc.stop()

    again = ServiceProcess(
        wal_path=tmp_path / "replay.wal", upstream_base=stub.url, output_path=tmp_path / "run2.log", extra_env=env,
        capacity=8,
    )  # fmt: skip
    try:
        again.wait_ready()
        assert sorted(e["key"] for e in _lru(again)) == ["k1", "k2", "k3"]
        assert again.call("GET", "/__replay/fixture").json()["present"] == 3
    finally:
        again.stop()
    assert fixture.read_bytes() == fixture_bytes, "the fixture file must not change"


def test_real_process_without_a_token_refuses_state_changes(tmp_path, stub_upstream):
    stub = stub_upstream()
    svc = ServiceProcess(
        wal_path=tmp_path / "replay.wal", upstream_base=stub.url, output_path=tmp_path / "run.log",
        extra_env={"REPLAY_ADMIN_TOKEN": ""},
    )  # fmt: skip
    try:
        svc.wait_ready()
        for path in ("clear", "compact", "crash", "fixture"):
            r = svc.call("POST", f"/__replay/{path}", headers=ADMIN, body=b"")
            assert r.status == 403 and r.json() == {"error": "admin_disabled"}, path
        assert svc.call("GET", "/__replay/stats").status == 200
        assert svc.proc.poll() is None
    finally:
        svc.stop()
