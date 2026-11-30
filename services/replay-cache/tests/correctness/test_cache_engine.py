from __future__ import annotations

import random
import threading
import time
from collections import Counter

import pytest

from support import T0, FakeClock, engine_lookup, make_engine, make_response, run_concurrently

pytestmark = pytest.mark.primitives


@pytest.fixture
def engines(tmp_path):
    made = []

    def _make(capacity: int = 8, *, wal: bool = False, clock=None):
        path = tmp_path / f"engine-{len(made)}.wal" if wal else None
        rig = make_engine(capacity, wal_path=path, clock=clock or FakeClock(T0))
        rig.path = path
        made.append(rig)
        return rig

    yield _make
    for rig in made:
        try:
            rig.engine.close()
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture(params=["memory", "wal"])
def rig(request, engines):
    return engines(8, wal=request.param == "wal")


def ok(body: bytes = b"payload"):
    return make_response(200, body)


def loader_of(response, calls: list | None = None):
    def loader():
        if calls is not None:
            calls.append(1)
        return response

    return loader


def test_recover_without_wal_reports_nothing(engines):
    from replay_cache.models import RecoveryReport

    r = engines(4, wal=False)
    assert r.report == RecoveryReport(wal_records=0, entries_restored=0, expired_dropped=0, truncated_bytes=0)


def test_first_call_is_miss_second_is_hit_loader_runs_once(rig):
    from replay_cache.models import Outcome

    calls: list = []
    resp = ok(b"first")
    got, outcome = rig.engine.get_or_load("k", loader_of(resp, calls), ttl_ms=60_000)
    assert (got, outcome) == (resp, Outcome.MISS)
    got2, outcome2 = rig.engine.get_or_load("k", loader_of(ok(b"other"), calls), ttl_ms=60_000)
    assert (got2, outcome2) == (resp, Outcome.HIT)
    assert len(calls) == 1
    assert isinstance(outcome, Outcome) and outcome == "MISS"


def test_distinct_keys_do_not_share_entries(rig):
    rig.engine.get_or_load("a", loader_of(ok(b"A")), ttl_ms=60_000)
    got, outcome = rig.engine.get_or_load("b", loader_of(ok(b"B")), ttl_ms=60_000)
    assert got.body == b"B" and outcome == "MISS"
    assert engine_lookup(rig.engine, "a").response.body == b"A"


def test_entry_timestamps_follow_the_clock_and_ttl(rig):
    rig.clock.set(T0 + 123)
    rig.engine.get_or_load("k", loader_of(ok()), ttl_ms=5_000)
    entry = engine_lookup(rig.engine, "k")
    assert entry.key == "k"
    assert entry.created_at_ms == T0 + 123
    assert entry.expires_at_ms == T0 + 123 + 5_000
    assert entry.response == ok()


def test_ttl_boundary_hit_just_before_miss_exactly_at_expiry(rig):
    calls: list = []
    rig.engine.get_or_load("k", loader_of(ok(b"v1"), calls), ttl_ms=1_000)
    rig.clock.advance(999)
    got, outcome = rig.engine.get_or_load("k", loader_of(ok(b"v2"), calls), ttl_ms=1_000)
    assert outcome == "HIT" and got.body == b"v1"
    rig.clock.advance(1)  # now == expires_at_ms
    got, outcome = rig.engine.get_or_load("k", loader_of(ok(b"v2"), calls), ttl_ms=1_000)
    assert outcome == "MISS" and got.body == b"v2"
    assert len(calls) == 2


def test_clear_removes_every_entry_and_reports_how_many(rig):
    for key in "abc":
        rig.engine.store(key, ok(key.encode()), ttl_ms=60_000)
    assert rig.engine.clear() == 3
    assert rig.engine.snapshot() == []
    assert rig.engine.stats().size == 0
    assert engine_lookup(rig.engine, "a") is None
    assert rig.engine.clear() == 0
    rig.engine.check_invariants()


def test_clear_keeps_counters_and_the_cache_stays_usable(rig):
    calls: list = []
    rig.engine.get_or_load("k", loader_of(ok(b"v1"), calls), ttl_ms=60_000)
    rig.engine.get_or_load("k", loader_of(ok(b"v1"), calls), ttl_ms=60_000)
    before = rig.engine.stats()
    assert (before.hits, before.misses) == (1, 1)
    rig.engine.clear()
    after = rig.engine.stats()
    assert (after.hits, after.misses, after.evictions, after.expirations) == (1, 1, 0, 0)
    got, outcome = rig.engine.get_or_load("k", loader_of(ok(b"v2"), calls), ttl_ms=60_000)
    assert outcome == "MISS" and got.body == b"v2"
    assert len(calls) == 2


def test_clear_also_removes_expired_entries_that_are_still_listed(rig):
    rig.engine.store("old", ok(), ttl_ms=100)
    rig.engine.store("new", ok(), ttl_ms=60_000)
    rig.clock.advance(200)
    assert rig.engine.clear() == 2
    assert rig.engine.snapshot() == []


def test_lookup_expiry_boundary_and_expiration_counter(rig):
    rig.engine.store("k", ok(), ttl_ms=500)
    rig.clock.advance(499)
    assert engine_lookup(rig.engine, "k") is not None
    rig.clock.advance(1)
    assert engine_lookup(rig.engine, "k") is None
    assert rig.engine.stats().expirations == 1
    assert rig.engine.stats().size == 0
    assert engine_lookup(rig.engine, "k") is None
    assert rig.engine.stats().expirations == 1, "an already-removed entry is not expired twice"


def test_lookup_of_absent_key_is_none(rig):
    assert engine_lookup(rig.engine, "nope") is None
    assert rig.engine.peek("nope") is None


def test_lookup_hit_returns_entry_with_response(rig):
    rig.engine.store("k", ok(b"body"), ttl_ms=1000)
    entry = engine_lookup(rig.engine, "k")
    assert entry.key == "k" and entry.response.body == b"body" and entry.response.status == 200


def test_32_threads_on_one_cold_key_make_one_loader_call(rig):
    from replay_cache.models import Outcome

    calls: list = []
    lock = threading.Lock()
    response = ok(b"shared-response")

    def loader():
        with lock:
            calls.append(threading.get_ident())
        time.sleep(0.1)
        return response

    results = run_concurrently(32, lambda i: rig.engine.get_or_load("cold", loader, ttl_ms=60_000))
    assert [exc for _, exc in results if exc is not None] == []
    values = [v for v, _ in results]
    assert len(calls) == 1, f"loader ran {len(calls)} times; single-flight is broken"
    assert all(resp == response for resp, _ in values), "all 32 callers must see equal responses"
    assert Counter(outcome for _, outcome in values) == {Outcome.MISS: 1, Outcome.COALESCED: 31}
    stats = rig.engine.stats()
    assert (stats.misses, stats.coalesced, stats.hits) == (1, 31, 0)
    assert stats.size == 1 and stats.inflight == 0
    rig.engine.check_invariants()


def test_inflight_gauge_and_late_arrivals_after_completion_are_hits(rig):
    release = threading.Event()
    entered = threading.Event()

    def loader():
        entered.set()
        assert release.wait(10)
        return ok(b"slow")

    leader = threading.Thread(target=lambda: rig.engine.get_or_load("k", loader, ttl_ms=60_000), daemon=True)
    leader.start()
    try:
        assert entered.wait(5)
        assert rig.engine.stats().inflight == 1
    finally:
        release.set()
        leader.join(10)
    assert not leader.is_alive()
    assert rig.engine.stats().inflight == 0
    _, outcome = rig.engine.get_or_load("k", loader_of(ok(b"x")), ttl_ms=60_000)
    assert outcome == "HIT"


def test_loader_runs_outside_the_lock(rig):
    entered = threading.Event()
    release = threading.Event()

    def slow_loader():
        entered.set()
        assert release.wait(15)
        return ok(b"slow")

    slow = threading.Thread(target=lambda: rig.engine.get_or_load("slow", slow_loader, ttl_ms=60_000), daemon=True)
    slow.start()
    try:
        assert entered.wait(5)
        done: list = []

        def other_work():
            done.append(rig.engine.get_or_load("fast", loader_of(ok(b"fast")), ttl_ms=60_000))
            done.append(engine_lookup(rig.engine, "fast"))
            done.append(rig.engine.stats())
            done.append(rig.engine.snapshot())
            done.append(rig.engine.store("third", ok(b"t"), ttl_ms=60_000))

        worker = threading.Thread(target=other_work, daemon=True)
        worker.start()
        worker.join(5)
        assert not worker.is_alive(), "engine operations block while a loader runs: the lock is held across the loader"
        assert done[0][0].body == b"fast" and done[0][1] == "MISS"
        assert done[1].response.body == b"fast"
        assert done[2].inflight == 1
    finally:
        release.set()
        slow.join(10)
    assert not slow.is_alive()
    assert engine_lookup(rig.engine, "slow").response.body == b"slow"


def test_non_200_is_not_stored_and_is_retried(rig):
    calls: list = []
    bad = make_response(503, b'{"error":"busy"}')
    got, outcome = rig.engine.get_or_load("k", loader_of(bad, calls), ttl_ms=60_000)
    assert got == bad and outcome == "MISS"
    assert engine_lookup(rig.engine, "k") is None
    assert rig.engine.stats().size == 0
    good = ok(b"now fine")
    got, outcome = rig.engine.get_or_load("k", loader_of(good, calls), ttl_ms=60_000)
    assert got == good and outcome == "MISS", "a non-200 must not be cached, so the next call loads again"
    assert len(calls) == 2


@pytest.mark.parametrize("status", [201, 204, 301, 400, 404, 429, 500])
def test_only_status_200_is_ever_stored_by_get_or_load(rig, status):
    rig.engine.get_or_load("k", loader_of(make_response(status, b"x")), ttl_ms=60_000)
    assert engine_lookup(rig.engine, "k") is None


def test_non_200_reaches_every_waiter_and_is_not_stored(rig):
    calls: list = []
    bad = make_response(429, b'{"error":"quota"}')

    def loader():
        calls.append(1)
        time.sleep(0.1)
        return bad

    results = run_concurrently(8, lambda i: rig.engine.get_or_load("k", loader, ttl_ms=60_000))
    assert [exc for _, exc in results if exc is not None] == []
    assert len(calls) == 1
    assert all(resp == bad for (resp, _), _exc in results)
    assert Counter(o for (_, o), _ in results) == {"MISS": 1, "COALESCED": 7}
    assert engine_lookup(rig.engine, "k") is None
    assert rig.engine.stats().inflight == 0


def test_non_200_is_not_written_to_the_wal(engines):
    r = engines(4, wal=True)
    before = r.wal.size_bytes()
    r.engine.get_or_load("k", loader_of(make_response(500, b"x")), ttl_ms=1000)
    assert r.wal.size_bytes() == before


def test_loader_exception_propagates_to_leader_and_all_waiters_then_retries(rig):
    calls: list = []

    def boom():
        calls.append(1)
        time.sleep(0.1)
        raise RuntimeError("boom")

    results = run_concurrently(8, lambda i: rig.engine.get_or_load("k", boom, ttl_ms=60_000))
    assert len(calls) == 1, "waiters must share the leader's failure rather than retry"
    errors = [exc for _, exc in results]
    assert all(isinstance(e, RuntimeError) and str(e) == "boom" for e in errors), errors
    assert engine_lookup(rig.engine, "k") is None
    assert rig.engine.stats().inflight == 0
    rig.engine.check_invariants()

    got, outcome = rig.engine.get_or_load("k", loader_of(ok(b"recovered"), calls), ttl_ms=60_000)
    assert outcome == "MISS" and got.body == b"recovered"
    assert len(calls) == 2


def test_loader_exception_in_single_call_propagates(rig):
    def boom():
        raise KeyError("missing")

    with pytest.raises(KeyError):
        rig.engine.get_or_load("k", boom, ttl_ms=1000)
    assert engine_lookup(rig.engine, "k") is None
    assert rig.engine.stats().inflight == 0


def test_store_200_stores_and_returns_true(rig):
    assert rig.engine.store("k", ok(b"v"), ttl_ms=3_000) is True
    entry = engine_lookup(rig.engine, "k")
    assert entry.response.body == b"v"
    assert entry.expires_at_ms == rig.clock() + 3_000
    assert entry.created_at_ms == rig.clock()


@pytest.mark.parametrize("status", [201, 304, 400, 404, 500])
def test_store_non_200_returns_false_and_leaves_existing_entry_untouched(rig, status):
    rig.engine.store("k", ok(b"old"), ttl_ms=3_000)
    before = engine_lookup(rig.engine, "k")
    assert rig.engine.store("k", make_response(status, b"new"), ttl_ms=9_000) is False
    after = engine_lookup(rig.engine, "k")
    assert after.response.body == b"old"
    assert (after.created_at_ms, after.expires_at_ms) == (before.created_at_ms, before.expires_at_ms)
    assert rig.engine.store("fresh", make_response(status, b"x"), ttl_ms=1000) is False
    assert engine_lookup(rig.engine, "fresh") is None


def test_store_overwrites_promotes_and_serves_new_value_as_hit(rig):
    rig.engine.store("a", ok(b"a1"), ttl_ms=10_000)
    rig.engine.store("b", ok(b"b1"), ttl_ms=10_000)
    rig.clock.advance(100)
    assert rig.engine.store("a", ok(b"a2"), ttl_ms=20_000) is True
    assert [v.key for v in rig.engine.snapshot()] == ["a", "b"]
    got, outcome = rig.engine.get_or_load("a", loader_of(ok(b"never")), ttl_ms=1)
    assert outcome == "HIT" and got.body == b"a2"
    entry = engine_lookup(rig.engine, "a")
    assert entry.expires_at_ms == T0 + 100 + 20_000
    assert rig.engine.stats().size == 2


def test_delete_removes_entry_and_reports(rig):
    rig.engine.store("k", ok(), ttl_ms=10_000)
    assert rig.engine.delete("k") is True
    assert rig.engine.delete("k") is False
    assert engine_lookup(rig.engine, "k") is None
    assert rig.engine.stats().size == 0
    _, outcome = rig.engine.get_or_load("k", loader_of(ok()), ttl_ms=10_000)
    assert outcome == "MISS"


def test_store_and_delete_are_logged_to_the_wal(engines):
    r = engines(4, wal=True)
    s0 = r.wal.size_bytes()
    r.engine.store("k", ok(b"v"), ttl_ms=1000)
    s1 = r.wal.size_bytes()
    assert s1 > s0
    r.engine.delete("k")
    assert r.wal.size_bytes() > s1
    s2 = r.wal.size_bytes()
    assert r.engine.store("k", make_response(500, b"x"), ttl_ms=1000) is False
    assert r.wal.size_bytes() == s2
    assert r.engine.stats().wal_bytes == r.wal.size_bytes()


def test_capacity_eviction_is_lru_and_counted(engines):
    r = engines(2, wal=False)
    for k in ("a", "b"):
        r.engine.get_or_load(k, loader_of(ok(k.encode())), ttl_ms=60_000)
    engine_lookup(r.engine, "a")  # b becomes LRU
    r.engine.get_or_load("c", loader_of(ok(b"c")), ttl_ms=60_000)
    assert engine_lookup(r.engine, "b") is None
    assert engine_lookup(r.engine, "a") is not None and engine_lookup(r.engine, "c") is not None
    stats = r.engine.stats()
    assert (stats.size, stats.capacity, stats.evictions) == (2, 2, 1)
    r.engine.check_invariants()


def test_store_eviction_is_counted(engines):
    r = engines(1, wal=False)
    r.engine.store("a", ok(), ttl_ms=1000)
    r.engine.store("b", ok(), ttl_ms=1000)
    assert engine_lookup(r.engine, "a") is None
    assert r.engine.stats().evictions == 1


def test_peek_does_not_promote_so_eviction_order_is_unchanged(engines):
    r = engines(3, wal=True)
    for k in ("a", "b", "c"):
        r.engine.store(k, ok(), ttl_ms=60_000)
    assert [v.key for v in r.engine.snapshot()] == ["c", "b", "a"]
    assert r.engine.peek("a") is not None
    assert [v.key for v in r.engine.snapshot()] == ["c", "b", "a"], "peek must not reorder"
    r.engine.store("d", ok(), ttl_ms=60_000)
    assert r.engine.peek("a") is None, "a was LRU and must have been evicted"
    assert r.engine.peek("b") is not None


def test_peek_never_writes_to_the_wal_but_lookup_does(engines):
    r = engines(4, wal=True)
    r.engine.store("k", ok(b"v"), ttl_ms=60_000)
    base = r.wal.size_bytes()
    for _ in range(5):
        assert r.engine.peek("k") is not None
    assert r.wal.size_bytes() == base, "peek must not append to the WAL"
    assert engine_lookup(r.engine, "k") is not None
    assert r.wal.size_bytes() > base, "lookup must append a TOUCH record"


def test_get_or_load_hit_records_a_touch_so_recency_survives_recovery(engines):
    """Crash recovery relies on hits reordering recency durably."""
    r = engines(4, wal=True)
    r.engine.store("k", ok(b"v"), ttl_ms=60_000)
    base = r.wal.size_bytes()
    _, outcome = r.engine.get_or_load("k", loader_of(ok(b"other")), ttl_ms=60_000)
    assert outcome == "HIT"
    assert r.wal.size_bytes() > base, "a get_or_load HIT must append a TOUCH record to the WAL"


def test_lookup_miss_never_writes_to_the_wal(engines):
    r = engines(4, wal=True)
    base = r.wal.size_bytes()
    assert engine_lookup(r.engine, "nope") is None
    assert r.engine.peek("nope") is None
    assert r.wal.size_bytes() == base


def test_get_or_load_hit_promotes_recency(rig):
    for k in ("a", "b", "c"):
        rig.engine.store(k, ok(), ttl_ms=60_000)
    rig.engine.get_or_load("a", loader_of(ok()), ttl_ms=60_000)
    assert [v.key for v in rig.engine.snapshot()] == ["a", "c", "b"]


def test_stats_counters_after_known_sequence(engines):
    r = engines(2, wal=False)
    from replay_cache.models import EngineStats

    zero = r.engine.stats()
    assert isinstance(zero, EngineStats)
    assert (zero.size, zero.capacity, zero.hits, zero.misses, zero.coalesced) == (0, 2, 0, 0, 0)
    assert (zero.evictions, zero.expirations, zero.inflight, zero.wal_bytes) == (0, 0, 0, 0)

    r.engine.get_or_load("a", loader_of(ok()), ttl_ms=100)
    r.engine.get_or_load("a", loader_of(ok()), ttl_ms=100)
    r.engine.get_or_load("a", loader_of(ok()), ttl_ms=100)
    r.engine.get_or_load("b", loader_of(ok()), ttl_ms=100)
    r.engine.get_or_load("c", loader_of(ok()), ttl_ms=100)  # miss, evicts a
    stats = r.engine.stats()
    assert (stats.hits, stats.misses, stats.coalesced) == (2, 3, 0)
    assert (stats.size, stats.evictions) == (2, 1)
    r.clock.advance(100)
    assert engine_lookup(r.engine, "b") is None
    assert r.engine.stats().expirations >= 1


def test_wal_bytes_in_stats_tracks_the_log(engines):
    r = engines(4, wal=True)
    assert r.engine.stats().wal_bytes == r.wal.size_bytes()
    r.engine.store("k", ok(b"x" * 100), ttl_ms=1000)
    assert r.engine.stats().wal_bytes == r.wal.size_bytes() > 100


def test_snapshot_shape_order_and_ttl_remaining(rig):
    from replay_cache.models import EntryView

    rig.engine.store("a", ok(b"aaaa"), ttl_ms=10_000)
    rig.clock.advance(1_000)
    rig.engine.store("b", ok(b"bb"), ttl_ms=5_000)
    rig.clock.advance(500)
    snap = rig.engine.snapshot()
    assert [v.key for v in snap] == ["b", "a"], "snapshot is MRU first"
    assert all(isinstance(v, EntryView) for v in snap)
    b, a = snap
    assert (b.created_at_ms, b.expires_at_ms, b.ttl_remaining_ms, b.size_bytes) == (T0 + 1_000, T0 + 6_000, 4_500, 2)
    assert (a.created_at_ms, a.expires_at_ms, a.ttl_remaining_ms, a.size_bytes) == (T0, T0 + 10_000, 8_500, 4)


def test_snapshot_order_follows_lookups(rig):
    for k in "abc":
        rig.engine.store(k, ok(), ttl_ms=60_000)
    engine_lookup(rig.engine, "a")
    assert [v.key for v in rig.engine.snapshot()] == ["a", "c", "b"]


def test_snapshot_ttl_never_negative(rig):
    rig.engine.store("a", ok(), ttl_ms=100)
    rig.engine.store("b", ok(), ttl_ms=10_000)
    rig.clock.advance(5_000)
    snap = rig.engine.snapshot()
    now = rig.clock()
    assert all(v.ttl_remaining_ms == max(0, v.expires_at_ms - now) for v in snap)
    assert "b" in [v.key for v in snap]


def test_snapshot_is_empty_for_empty_engine(rig):
    assert rig.engine.snapshot() == []


def test_compact_without_wal_returns_zeros(engines):
    from replay_cache.models import CompactionResult

    r = engines(4, wal=False)
    r.engine.store("a", ok(), ttl_ms=1000)
    assert r.engine.compact() == CompactionResult(bytes_before=0, bytes_after=0, entries_written=0)


def test_compact_shrinks_wal_and_preserves_state_and_order(engines):
    r = engines(4, wal=True)
    for k in "abc":
        r.engine.store(k, ok(k.encode()), ttl_ms=60_000)
    for _ in range(50):
        engine_lookup(r.engine, "b")
    r.engine.store("c", ok(b"c2"), ttl_ms=60_000)
    r.engine.delete("a")
    before_snap = r.engine.snapshot()
    before_bytes = r.wal.size_bytes()
    result = r.engine.compact()
    assert result.entries_written == 2
    assert result.bytes_before == before_bytes
    assert result.bytes_after < before_bytes
    assert result.bytes_after == r.wal.size_bytes() == r.engine.stats().wal_bytes
    assert r.engine.snapshot() == before_snap
    r.engine.check_invariants()
    r.engine.store("d", ok(b"d"), ttl_ms=60_000)
    assert engine_lookup(r.engine, "d") is not None


@pytest.mark.parametrize("use_wal", [False, True])
def test_randomized_concurrent_stress_keeps_invariants(engines, use_wal):
    clock = FakeClock(T0)
    r = engines(8, wal=use_wal, clock=clock)
    engine = r.engine
    keys = [f"k{i}" for i in range(20)]
    ttl_choices = [100_000] if use_wal else [50, 500, 100_000]
    ops_per_thread = 150 if use_wal else 400
    problems: list[str] = []
    plock = threading.Lock()

    def report(msg: str) -> None:
        with plock:
            problems.append(msg)

    def value_for(key: str) -> bytes:
        return f"v:{key}".encode()

    def worker(i: int) -> None:
        rng = random.Random(1234 + i)
        for n in range(ops_per_thread):
            key = rng.choice(keys)
            ttl = rng.choice(ttl_choices)
            clock.advance(rng.randint(0, 10))
            op = rng.choice(["load", "load", "load", "lookup", "peek", "store", "delete", "snapshot", "stats"])
            try:
                if op == "load":
                    mode = rng.random()

                    def loader(key=key, mode=mode):
                        time.sleep(rng.random() * 0.001)
                        if mode < 0.05:
                            raise ValueError(f"loader-failed:{key}")
                        if mode < 0.15:
                            return make_response(500, f"err:{key}".encode())
                        return make_response(200, value_for(key))

                    try:
                        resp, outcome = engine.get_or_load(key, loader, ttl_ms=ttl)
                    except ValueError as exc:
                        if f"loader-failed:{key}" != str(exc):
                            report(f"unexpected loader error {exc!r}")
                        continue
                    expected = {200: value_for(key), 500: f"err:{key}".encode()}
                    if resp.body != expected.get(resp.status):
                        report(f"load({key}) returned foreign body {resp.body!r} status {resp.status}")
                elif op in ("lookup", "peek"):
                    entry = engine_lookup(engine, key) if op == "lookup" else engine.peek(key)
                    if entry is not None and entry.response.body != value_for(key):
                        report(f"{op}({key}) returned foreign body {entry.response.body!r}")
                elif op == "store":
                    engine.store(key, make_response(200, value_for(key)), ttl_ms=ttl)
                elif op == "delete":
                    engine.delete(key)
                elif op == "snapshot":
                    snap = engine.snapshot()
                    names = [v.key for v in snap]
                    if len(set(names)) != len(names) or len(names) > 8:
                        report(f"bad snapshot {names}")
                else:
                    stats = engine.stats()
                    if stats.size > stats.capacity or stats.inflight < 0:
                        report(f"bad stats {stats}")
                if use_wal and i == 0 and n % 50 == 49:
                    engine.compact()
            except Exception as exc:  # noqa: BLE001
                report(f"{op}({key}) raised {exc!r}")

    results = run_concurrently(8, lambda i: worker(i), timeout=120)
    assert [exc for _, exc in results if exc is not None] == []
    assert problems == []
    engine.check_invariants()
    stats = engine.stats()
    assert stats.inflight == 0
    assert stats.size <= stats.capacity == 8
    assert stats.hits + stats.misses + stats.coalesced > 0
    live_now = [(v.key, v.expires_at_ms) for v in engine.snapshot() if v.ttl_remaining_ms > 0]

    if use_wal:
        recovered = make_engine(8, wal_path=r.path, clock=clock)
        try:
            again = [(v.key, v.expires_at_ms) for v in recovered.engine.snapshot() if v.ttl_remaining_ms > 0]
            assert again == live_now
            recovered.engine.check_invariants()
        finally:
            recovered.wal.close()


def _entry(key: str, *, expires_at_ms: int = T0 + 60_000):
    from support import make_entry

    return make_entry(key, created_at_ms=T0, expires_at_ms=expires_at_ms)


def test_replace_all_swaps_the_contents_and_keeps_the_order(rig):
    rig.engine.store("old", ok(), ttl_ms=60_000)
    assert rig.engine.replace_all([_entry("a"), _entry("b"), _entry("c")]) == 3
    assert [v.key for v in rig.engine.snapshot()] == ["c", "b", "a"]  # MRU first
    assert engine_lookup(rig.engine, "old") is None
    assert engine_lookup(rig.engine, "a") is not None
    rig.engine.check_invariants()


def test_replace_all_keeps_counters_and_the_cache_stays_usable(rig):
    calls: list = []
    rig.engine.get_or_load("k", loader_of(ok(b"v1"), calls), ttl_ms=60_000)
    rig.engine.get_or_load("k", loader_of(ok(b"v1"), calls), ttl_ms=60_000)
    rig.engine.replace_all([_entry("a")])
    stats = rig.engine.stats()
    assert (stats.hits, stats.misses, stats.evictions, stats.size) == (1, 1, 0, 1)
    rig.engine.store("b", ok(), ttl_ms=60_000)
    assert [v.key for v in rig.engine.snapshot()] == ["b", "a"]


def test_replace_all_with_nothing_empties_the_cache_and_is_idempotent(rig):
    rig.engine.store("x", ok(), ttl_ms=60_000)
    assert rig.engine.replace_all([]) == 0
    assert rig.engine.replace_all([]) == 0
    assert rig.engine.snapshot() == []


def test_replace_all_drops_the_oldest_when_over_capacity(engines):
    rig = engines(2, wal=True)
    assert rig.engine.replace_all([_entry(k) for k in "abcd"]) == 2
    assert [v.key for v in rig.engine.snapshot()] == ["d", "c"]
    assert rig.engine.stats().evictions == 0, "a load is not an eviction"


def test_replace_all_is_log_first_so_a_failed_rewrite_changes_nothing(engines, monkeypatch):
    rig = engines(8, wal=True)
    rig.engine.store("keep", ok(), ttl_ms=60_000)

    def boom(live):
        raise OSError("disk full")

    monkeypatch.setattr(rig.wal, "compact", boom)
    with pytest.raises(OSError):
        rig.engine.replace_all([_entry("new")])
    assert [v.key for v in rig.engine.snapshot()] == ["keep"]
    rig.engine.check_invariants()
