"""The enabled crash path is not exercised in-process; integrity/test_crash_recovery.py covers it."""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import threading
import time

import pytest

from support import ADMIN, ADMIN_TOKEN, FakeEngine, T0, make_config, make_response


def _log(capacity: int = 50):
    from replay_cache.request_log import RequestLog

    return RequestLog(capacity)


def _log_entry(i: int, **kw):
    from replay_cache.request_log import RequestLogEntry

    fields = dict(
        ts_ms=T0 + i, method="POST", path=f"/v1beta/models/m{i}:generateContent", mode="auto",
        outcome="MISS", status=200, key=f"{i:064x}", latency_ms=1.5 + i,
    )  # fmt: skip
    fields.update(kw)
    return RequestLogEntry(**fields)


def _call(method: str, path: str, *, engine=None, log=None, config=None, headers=None, fixture=None):
    """Sends the admin token unless ``headers`` says otherwise."""
    from replay_cache.control import handle_control

    return handle_control(
        method,
        path,
        engine=engine if engine is not None else FakeEngine(),
        request_log=log if log is not None else _log(),
        config=config if config is not None else make_config(),
        headers=ADMIN if headers is None else headers,
        fixture=fixture,
    )


def _json(resp):
    return json.loads(resp.body)


def test_health():
    resp = _call("GET", "/__replay/health")
    assert resp.status == 200
    assert _json(resp) == {"status": "ok"}
    assert resp.headers.get("content-type", "").startswith("application/json")


def test_health_ignores_query_string():
    resp = _call("GET", "/__replay/health?verbose=1")
    assert resp.status == 200 and _json(resp) == {"status": "ok"}


def test_stats_is_asdict_of_engine_stats():
    from replay_cache.models import EngineStats

    engine = FakeEngine()
    engine.stats_value = EngineStats(
        size=3, capacity=10, hits=11, misses=4, coalesced=2, evictions=5, expirations=1, inflight=0, wal_bytes=4096
    )
    resp = _call("GET", "/__replay/stats", engine=engine)
    assert resp.status == 200
    assert _json(resp) == dataclasses.asdict(engine.stats_value)
    assert set(_json(resp)) == {
        "size", "capacity", "hits", "misses", "coalesced", "evictions", "expirations", "inflight", "wal_bytes",
    }  # fmt: skip


def test_lru_lists_entries_mru_first_in_engine_order():
    engine = FakeEngine()
    for key in ("a", "b", "c"):
        engine.store(key, make_response(200, key.encode() * 3), ttl_ms=5000)
    resp = _call("GET", "/__replay/lru", engine=engine)
    assert resp.status == 200
    body = _json(resp)
    assert set(body) == {"entries"}
    assert [e["key"] for e in body["entries"]] == ["c", "b", "a"]
    assert body["entries"] == [dataclasses.asdict(v) for v in engine.snapshot()]
    first = body["entries"][0]
    assert set(first) == {"key", "created_at_ms", "expires_at_ms", "ttl_remaining_ms", "size_bytes"}
    assert first["size_bytes"] == 3
    assert first["ttl_remaining_ms"] == 5000


def test_lru_empty():
    resp = _call("GET", "/__replay/lru")
    assert resp.status == 200
    assert _json(resp) == {"entries": []}


def test_requests_newest_first_with_entry_shape():
    log = _log()
    entries = [_log_entry(i) for i in range(3)]
    for e in entries:
        log.append(e)
    resp = _call("GET", "/__replay/requests", log=log)
    assert resp.status == 200
    body = _json(resp)
    assert set(body) == {"requests"}
    assert body["requests"] == [dataclasses.asdict(e) for e in reversed(entries)]
    assert set(body["requests"][0]) == {
        "ts_ms", "method", "path", "mode", "outcome", "status", "key", "latency_ms",
    }  # fmt: skip


def test_requests_limit_query():
    log = _log()
    entries = [_log_entry(i) for i in range(5)]
    for e in entries:
        log.append(e)
    resp = _call("GET", "/__replay/requests?limit=2", log=log)
    assert resp.status == 200
    assert _json(resp)["requests"] == [dataclasses.asdict(e) for e in (entries[4], entries[3])]
    assert len(_json(_call("GET", "/__replay/requests?limit=100", log=log))["requests"]) == 5
    assert len(_json(_call("GET", "/__replay/requests?limit=1", log=log))["requests"]) == 1


def test_requests_empty_and_null_key_serialised():
    assert _json(_call("GET", "/__replay/requests")) == {"requests": []}
    log = _log()
    log.append(_log_entry(0, key=None, outcome="REJECTED", status=401))
    (item,) = _json(_call("GET", "/__replay/requests", log=log))["requests"]
    assert item["key"] is None and item["outcome"] == "REJECTED"


def test_compact_returns_compaction_result_and_calls_engine():
    from replay_cache.models import CompactionResult

    engine = FakeEngine()
    engine.compaction_value = CompactionResult(bytes_before=900, bytes_after=300, entries_written=7)
    resp = _call("POST", "/__replay/compact", engine=engine)
    assert resp.status == 200
    assert _json(resp) == {"bytes_before": 900, "bytes_after": 300, "entries_written": 7}
    assert engine.names.count("compact") == 1


def test_clear_returns_evicted_count_and_calls_engine():
    engine = FakeEngine()
    for key in "abc":
        engine.entries[key] = object()
    resp = _call("POST", "/__replay/clear", engine=engine)
    assert resp.status == 200
    assert _json(resp) == {"evicted": 3}
    assert engine.names.count("clear") == 1
    assert engine.entries == {}


@pytest.fixture
def kill_guard(monkeypatch):
    killed: list[tuple] = []
    monkeypatch.setattr(os, "kill", lambda *a, **k: killed.append(("os.kill", a)))
    monkeypatch.setattr(os, "_exit", lambda *a, **k: killed.append(("os._exit", a)))
    monkeypatch.setattr(signal, "raise_signal", lambda *a, **k: killed.append(("raise_signal", a)))
    return killed


def test_crash_disabled_is_403_and_does_not_kill(kill_guard):
    engine = FakeEngine()
    threads_before = threading.active_count()
    resp = _call("POST", "/__replay/crash", engine=engine, config=make_config(allow_crash=False))
    assert resp.status == 403
    assert _json(resp) == {"error": "crash_disabled"}
    time.sleep(0.4)  # the enabled path kills ~100 ms later; nothing may be scheduled when disabled
    assert kill_guard == []
    assert engine.calls == []
    assert threading.active_count() <= threads_before


def test_crash_disabled_is_the_default(kill_guard):
    resp = _call("POST", "/__replay/crash")
    assert resp.status == 403
    assert kill_guard == []


def test_crash_wrong_method_is_405_and_does_not_kill(kill_guard):
    resp = _call("GET", "/__replay/crash", config=make_config(allow_crash=True))
    assert resp.status == 405
    assert _json(resp) == {"error": "method_not_allowed"}
    time.sleep(0.3)
    assert kill_guard == []


@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/__replay/nope"),
        ("GET", "/__replay/"),
        ("GET", "/__replay/health/extra"),
        ("POST", "/__replay/unknown"),
        ("DELETE", "/__replay/whatever?x=1"),
        ("GET", "/__replay/stats/"),
    ],
)
def test_unknown_control_paths_are_404(method, path):
    resp = _call(method, path)
    assert resp.status == 404
    assert _json(resp) == {"error": "not_found"}


@pytest.mark.parametrize(
    "method, path",
    [
        ("POST", "/__replay/health"),
        ("PUT", "/__replay/health"),
        ("POST", "/__replay/stats"),
        ("DELETE", "/__replay/stats"),
        ("POST", "/__replay/lru"),
        ("POST", "/__replay/requests"),
        ("POST", "/__replay/requests?limit=1"),
        ("GET", "/__replay/compact"),
        ("PUT", "/__replay/compact"),
        ("GET", "/__replay/clear"),
        ("PUT", "/__replay/clear"),
        ("DELETE", "/__replay/clear"),
        ("GET", "/__replay/crash"),
        ("DELETE", "/__replay/crash"),
    ],
)
def test_wrong_method_on_known_path_is_405(method, path, kill_guard):
    engine = FakeEngine()
    resp = _call(method, path, engine=engine)
    assert resp.status == 405
    assert _json(resp) == {"error": "method_not_allowed"}
    assert not {"compact", "clear"} & set(engine.names), "a 405 must not run the action"
    assert kill_guard == []


def test_control_responses_are_gateway_responses_with_json_bodies():
    from replay_cache.gateway import GatewayResponse

    for method, path in (("GET", "/__replay/health"), ("GET", "/__replay/nope"), ("PUT", "/__replay/health")):
        resp = _call(method, path)
        assert isinstance(resp, GatewayResponse)
        assert isinstance(resp.body, bytes)
        assert resp.stream is None
        assert isinstance(_json(resp), dict)


# --- admin token -------------------------------------------------------------------------------------------------

_ADMIN_ROUTES = ["/__replay/clear", "/__replay/compact", "/__replay/crash", "/__replay/fixture"]
_BAD_HEADERS = [
    pytest.param({}, id="no-header"),
    pytest.param({"authorization": "Bearer wrong"}, id="wrong-token"),
    pytest.param({"authorization": ""}, id="empty"),
    pytest.param({"authorization": ADMIN_TOKEN}, id="no-scheme"),
    pytest.param({"authorization": f"Basic {ADMIN_TOKEN}"}, id="wrong-scheme"),
    pytest.param({"authorization": f"Bearer {ADMIN_TOKEN}x"}, id="token-prefix-extended"),
    pytest.param({"authorization": f"Bearer {ADMIN_TOKEN[:-1]}"}, id="token-prefix"),
    pytest.param({"x-admin-token": ADMIN_TOKEN}, id="token-in-wrong-header"),
]


@pytest.mark.parametrize("path", _ADMIN_ROUTES)
@pytest.mark.parametrize("headers", _BAD_HEADERS)
def test_state_changing_routes_reject_a_missing_or_wrong_token(path, headers, kill_guard):
    engine = FakeEngine()
    resp = _call("POST", path, engine=engine, headers=headers, config=make_config(allow_crash=True))
    assert resp.status == 401
    assert _json(resp) == {"error": "unauthorized"}
    assert resp.headers["www-authenticate"] == "Bearer"
    assert engine.calls == [], "a rejected call must not touch the cache"
    time.sleep(0.3)
    assert kill_guard == []


@pytest.mark.parametrize(
    "path, status",
    [
        ("/__replay/clear", 200),
        ("/__replay/compact", 200),
        ("/__replay/crash", 403),  # authorised, but crashing is disabled in this config
        ("/__replay/fixture", 409),  # authorised, but no fixture is configured
    ],
)
@pytest.mark.parametrize("headers", [ADMIN, {"authorization": f"bearer {ADMIN_TOKEN}"}])
def test_state_changing_routes_accept_the_token(path, status, headers, kill_guard):
    resp = _call("POST", path, headers=headers, config=make_config(allow_crash=False))
    assert resp.status == status
    if path == "/__replay/crash":
        assert _json(resp) == {"error": "crash_disabled"}, "the crash gate still applies after auth"


@pytest.mark.parametrize("path", _ADMIN_ROUTES)
@pytest.mark.parametrize("supplied", [None, ADMIN_TOKEN, "anything"])
def test_without_a_configured_token_every_state_change_is_refused(path, supplied, kill_guard):
    engine = FakeEngine()
    headers = {} if supplied is None else {"authorization": f"Bearer {supplied}"}
    resp = _call(
        "POST", path, engine=engine, headers=headers, config=make_config(admin_token=None, allow_crash=True)
    )
    assert resp.status == 403
    assert _json(resp) == {"error": "admin_disabled"}
    assert engine.calls == []
    time.sleep(0.3)
    assert kill_guard == []


def test_an_empty_configured_token_is_the_same_as_none():
    resp = _call("POST", "/__replay/clear", config=make_config(admin_token=""), headers={"authorization": "Bearer "})
    assert resp.status == 403


@pytest.mark.parametrize("config", [make_config(), make_config(admin_token=None)])
def test_read_routes_need_no_token(config):
    for path in ("/__replay/health", "/__replay/stats", "/__replay/lru", "/__replay/requests", "/__replay/fixture"):
        assert _call("GET", path, config=config, headers={}).status == 200, path


def test_404_and_405_come_before_the_auth_check():
    assert _call("POST", "/__replay/nope", headers={}).status == 404
    assert _call("GET", "/__replay/clear", headers={}).status == 405
    assert _call("DELETE", "/__replay/fixture", headers={}).status == 405


def test_the_token_never_appears_in_a_response():
    for headers in ({}, {"authorization": "Bearer wrong"}, ADMIN):
        for path in _ADMIN_ROUTES:
            resp = _call("POST", path, headers=headers)
            blob = resp.body + repr(resp.headers).encode()
            assert ADMIN_TOKEN.encode() not in blob


# --- fixture -----------------------------------------------------------------------------------------------------


class _Source:
    def __init__(self, entries=None, error=None):
        self._entries, self._error = entries or [], error

    def entries(self):
        if self._error is not None:
            from replay_cache.fixture import FixtureError

            raise FixtureError(self._error)
        return list(self._entries)


def _entries(*keys, expires_at_ms=T0 + 10**9):
    from support import make_entry

    return [make_entry(k, created_at_ms=T0, expires_at_ms=expires_at_ms) for k in keys]


def test_fixture_status_when_not_configured():
    resp = _call("GET", "/__replay/fixture", headers={})
    assert resp.status == 200 and _json(resp) == {"configured": False, "available": 0, "present": 0}


def test_fixture_load_when_not_configured_is_409():
    engine = FakeEngine()
    resp = _call("POST", "/__replay/fixture", engine=engine)
    assert resp.status == 409 and _json(resp) == {"error": "fixture_not_configured"}
    assert engine.calls == []


@pytest.mark.parametrize("code", ["fixture_missing", "fixture_unreadable"])
def test_fixture_errors_are_409_and_leave_the_cache_alone(code):
    engine = FakeEngine()
    engine.entries["keep"] = object()
    for method in ("GET", "POST"):
        resp = _call(method, "/__replay/fixture", engine=engine, fixture=_Source(error=code))
        assert resp.status == 409 and _json(resp) == {"error": code}
    assert "replace_all" not in engine.names and set(engine.entries) == {"keep"}


def test_fixture_status_counts_available_and_present_live_entries():
    engine = FakeEngine()
    for entry in _entries("a", "b", "other"):
        engine.entries[entry.key] = entry
    engine.entries["b"] = _entries("b", expires_at_ms=T0 - 1)[0]  # listed but expired: not present
    resp = _call("GET", "/__replay/fixture", engine=engine, headers={}, fixture=_Source(_entries("a", "b", "c")))
    assert resp.status == 200
    assert _json(resp) == {"configured": True, "available": 3, "present": 1}


def test_fixture_load_replaces_the_cache_and_reports_how_many():
    engine = FakeEngine()
    engine.entries["unrelated"] = object()
    resp = _call("POST", "/__replay/fixture", engine=engine, fixture=_Source(_entries("a", "b")))
    assert resp.status == 200 and _json(resp) == {"loaded": 2}
    assert engine.calls_named("replace_all") == [{"keys": ["a", "b"]}]
    assert set(engine.entries) == {"a", "b"}
