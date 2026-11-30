from __future__ import annotations

import random

import pytest

from support import make_entry

pytestmark = pytest.mark.primitives


def _cache(capacity: int = 3):
    from replay_cache.lru import LRUCache

    return LRUCache(capacity)


def _mru_keys(cache) -> list[str]:
    return [e.key for e in reversed(cache.entries_lru_to_mru())]


def _fill(cache, *keys: str, expires_at_ms: int = 1_000_000):  # == make_entry's default
    for k in keys:
        cache.put(make_entry(k, expires_at_ms=expires_at_ms))


@pytest.mark.parametrize("capacity", [0, -1, -100])
def test_capacity_below_one_is_rejected(capacity):
    from replay_cache.lru import LRUCache

    with pytest.raises(ValueError):
        LRUCache(capacity)


def test_capacity_one_is_valid():
    c = _cache(1)
    assert c.put(make_entry("a")) == []
    assert c.put(make_entry("b")) == ["a"]
    assert _mru_keys(c) == ["b"]
    c.check_invariants()


def test_empty_cache():
    c = _cache(3)
    assert len(c) == 0
    assert _mru_keys(c) == []
    assert c.entries_lru_to_mru() == []
    assert c.get("x", 0) is None
    assert c.peek("x", 0) is None
    assert "x" not in c
    assert c.touch("x", 0) is False
    assert c.delete("x") is False
    c.check_invariants()


def test_put_then_get_returns_the_entry():
    c = _cache()
    e = make_entry("a", body=b"payload")
    assert c.put(e) == []
    got = c.get("a", now_ms=0)
    assert got == e
    assert got.response.body == b"payload"
    assert len(c) == 1 and "a" in c


def test_get_unknown_key_is_none():
    c = _cache()
    _fill(c, "a")
    assert c.get("zzz", 0) is None
    assert _mru_keys(c) == ["a"]


def test_entries_are_ordered_lru_first():
    c = _cache(5)
    _fill(c, "a", "b", "c")
    assert [e.key for e in c.entries_lru_to_mru()] == ["a", "b", "c"]
    assert c.entries_lru_to_mru()[0] == make_entry("a")


def test_entries_lru_to_mru_lists_least_recently_used_first_and_follows_promotion():
    c = _cache(4)
    _fill(c, "a", "b", "c", "d")
    c.get("b", 0)
    assert [e.key for e in c.entries_lru_to_mru()] == ["a", "c", "d", "b"]


def test_eviction_removes_least_recently_used_and_reports_it():
    c = _cache(3)
    assert c.put(make_entry("a")) == []
    assert c.put(make_entry("b")) == []
    assert c.put(make_entry("c")) == []
    assert c.put(make_entry("d")) == ["a"]
    assert _mru_keys(c) == ["d", "c", "b"]
    assert "a" not in c and len(c) == 3
    assert c.get("a", 0) is None
    c.check_invariants()


def test_evicted_keys_come_back_in_eviction_order_across_puts():
    c = _cache(2)
    evicted: list[str] = []
    for k in "abcdef":
        evicted += c.put(make_entry(k))
    assert evicted == ["a", "b", "c", "d"]
    assert _mru_keys(c) == ["f", "e"]


def test_get_promotes_so_a_different_key_is_evicted():
    c = _cache(3)
    _fill(c, "a", "b", "c")
    assert c.get("a", 0) is not None
    assert _mru_keys(c) == ["a", "c", "b"]
    assert c.put(make_entry("d")) == ["b"]
    assert _mru_keys(c) == ["d", "a", "c"]


def test_peek_does_not_promote():
    c = _cache(3)
    _fill(c, "a", "b", "c")
    assert c.peek("a", 0) == make_entry("a")
    assert _mru_keys(c) == ["c", "b", "a"]
    assert c.put(make_entry("d")) == ["a"]


def test_peek_does_not_change_len_or_membership_of_live_entries():
    c = _cache(3)
    _fill(c, "a", "b")
    for _ in range(5):
        c.peek("a", 0)
    assert len(c) == 2 and _mru_keys(c) == ["b", "a"]


def test_overwrite_promotes_replaces_and_does_not_grow():
    c = _cache(3)
    _fill(c, "a", "b", "c")
    new = make_entry("a", body=b"new", expires_at_ms=99_999)
    assert c.put(new) == []
    assert len(c) == 3
    assert _mru_keys(c) == ["a", "c", "b"]
    got = c.get("a", 0)
    assert got == new and got.response.body == b"new" and got.expires_at_ms == 99_999
    c.check_invariants()


def test_overwrite_at_capacity_never_evicts():
    c = _cache(2)
    _fill(c, "a", "b")
    for _ in range(5):
        assert c.put(make_entry("a", body=b"x")) == []
        assert c.put(make_entry("b", body=b"y")) == []
    assert len(c) == 2
    assert sorted(_mru_keys(c)) == ["a", "b"]


def test_touch_promotes_without_returning_entry_and_reports_presence():
    c = _cache(3)
    _fill(c, "a", "b", "c")
    assert c.touch("a", 0) is True
    assert _mru_keys(c) == ["a", "c", "b"]
    assert c.touch("missing", 0) is False
    assert _mru_keys(c) == ["a", "c", "b"]
    assert c.put(make_entry("d")) == ["b"]


def test_touch_of_mru_is_a_noop_on_order():
    c = _cache(3)
    _fill(c, "a", "b", "c")
    assert c.touch("c", 0) is True
    assert _mru_keys(c) == ["c", "b", "a"]
    c.check_invariants()


def test_delete_removes_and_reports():
    c = _cache(3)
    _fill(c, "a", "b", "c")
    assert c.delete("b") is True
    assert c.delete("b") is False
    assert _mru_keys(c) == ["c", "a"] and len(c) == 2 and "b" not in c
    assert c.delete("c") is True
    assert c.delete("a") is True
    assert len(c) == 0 and _mru_keys(c) == []
    c.check_invariants()
    assert c.put(make_entry("z")) == []


def test_get_expires_at_exact_boundary_and_removes_the_entry():
    c = _cache()
    c.put(make_entry("a", expires_at_ms=1000))
    assert c.get("a", 999) is not None
    assert c.get("a", 1000) is None, "expires_at_ms <= now_ms means expired"
    assert len(c) == 0 and "a" not in c
    assert c.get("a", 0) is None, "an expired get removes the entry for good"
    c.check_invariants()


def test_get_after_expiry_with_later_time():
    c = _cache()
    c.put(make_entry("a", expires_at_ms=1000))
    assert c.get("a", 5000) is None
    assert len(c) == 0


def test_peek_never_returns_expired_entries():
    c = _cache()
    c.put(make_entry("a", expires_at_ms=1000))
    assert c.peek("a", 999) is not None
    assert c.peek("a", 1000) is None
    assert c.peek("a", 2000) is None
    c.check_invariants()


def test_peek_of_live_entry_after_expired_peek_of_other_key_is_unaffected():
    c = _cache()
    c.put(make_entry("old", expires_at_ms=10))
    c.put(make_entry("new", expires_at_ms=10_000))
    assert c.peek("old", 50) is None
    assert c.peek("new", 50) == make_entry("new", expires_at_ms=10_000)


def test_touch_of_expired_entry_is_false_and_does_not_resurrect():
    c = _cache()
    c.put(make_entry("a", expires_at_ms=1000))
    c.put(make_entry("b", expires_at_ms=10_000))
    assert c.touch("a", 1000) is False
    assert c.get("a", 1000) is None
    assert c.touch("b", 1000) is True


def test_overwrite_replaces_expiry():
    c = _cache()
    c.put(make_entry("a", expires_at_ms=100))
    c.put(make_entry("a", expires_at_ms=5000))
    assert c.get("a", 1000) is not None


def test_eviction_ignores_expiry_it_is_purely_lru():
    c = _cache(2)
    c.put(make_entry("live", expires_at_ms=10_000))
    c.put(make_entry("dead", expires_at_ms=1))
    assert c.put(make_entry("new", expires_at_ms=10_000)) == ["live"]


def test_check_invariants_holds_through_simple_operations():
    c = _cache(3)
    c.check_invariants()
    for k in "abcde":
        c.put(make_entry(k))
        c.check_invariants()
    c.get("d", 0)
    c.check_invariants()
    c.touch("e", 0)
    c.check_invariants()
    c.delete("e")
    c.check_invariants()


class ModelLRU:
    """Index 0 is MRU."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.order: list[str] = []
        self.entries: dict[str, object] = {}

    def put(self, entry) -> list[str]:
        if entry.key in self.order:
            self.order.remove(entry.key)
        self.order.insert(0, entry.key)
        self.entries[entry.key] = entry
        evicted = []
        while len(self.order) > self.capacity:
            victim = self.order.pop()
            del self.entries[victim]
            evicted.append(victim)
        return evicted

    def expired(self, key: str, now: int) -> bool:
        return key in self.entries and self.entries[key].expires_at_ms <= now

    def get(self, key: str, now: int):
        if key not in self.entries:
            return None
        if self.expired(key, now):
            self.delete(key)
            return None
        self.order.remove(key)
        self.order.insert(0, key)
        return self.entries[key]

    def delete(self, key: str) -> bool:
        if key not in self.entries:
            return False
        self.order.remove(key)
        del self.entries[key]
        return True


@pytest.mark.parametrize("capacity", [1, 2, 5, 17])
@pytest.mark.parametrize("seed", [20260717, 7])
def test_random_operation_sequence_matches_reference_model(capacity, seed):
    rng = random.Random(seed * 1000 + capacity)
    cache = _cache(capacity)
    model = ModelLRU(capacity)
    keys = [f"k{i}" for i in range(12)]
    now = 0
    serial = 0

    def sync_if_implementation_dropped(key: str) -> None:
        """peek/touch of an expired entry may or may not remove it; follow the implementation."""
        if key in model.entries and key not in cache:
            model.delete(key)

    for step in range(3000):
        now += rng.randint(0, 30)
        op = rng.choice(["put", "put", "get", "get", "peek", "touch", "delete"])
        key = rng.choice(keys)
        ctx = f"step={step} op={op} key={key} now={now} model={model.order}"
        if op == "put":
            serial += 1
            entry = make_entry(key, body=f"v{serial}".encode(), expires_at_ms=now + rng.randint(-5, 200))
            assert cache.put(entry) == model.put(entry), ctx
        elif op == "get":
            assert cache.get(key, now) == model.get(key, now), ctx
        elif op == "peek":
            expected = model.entries.get(key)
            if expected is not None and model.expired(key, now):
                expected = None
            assert cache.peek(key, now) == expected, ctx
            sync_if_implementation_dropped(key)
        elif op == "touch":
            live = key in model.entries and not model.expired(key, now)
            assert cache.touch(key, now) is live, ctx
            if live:
                model.get(key, now)
            else:
                sync_if_implementation_dropped(key)
        else:
            assert cache.delete(key) is model.delete(key), ctx
        assert _mru_keys(cache) == model.order, ctx
        assert len(cache) == len(model.order), ctx
        assert (key in cache) == (key in model.entries), ctx
        cache.check_invariants()
