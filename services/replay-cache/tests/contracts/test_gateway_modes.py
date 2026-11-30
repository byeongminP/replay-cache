from __future__ import annotations

import json

import pytest

from support import (
    DEFAULT_BODY,
    GEMINI_PATH,
    UPSTREAM_BASE,
    T0,
    header,
    json_body,
    make_response,
    make_rig,
    response_bytes,
    response_json,
)

STREAM_PATH = "/v1beta/models/gemini-x:streamGenerateContent"
SSE_PATH = GEMINI_PATH + "?alt=sse"
OPENAI_PATH = "/v1/chat/completions"
OPENAI_STREAM_BODY = json_body(model="m", stream=True, messages=[{"role": "user", "content": "hi"}])


@pytest.fixture
def rig():
    return make_rig()


def key_for(path: str = GEMINI_PATH, body: bytes = DEFAULT_BODY, api_key: str = "client-key") -> str:
    from replay_cache.keys import cache_key

    return cache_key(api_key, path, body)


def seed(rig, *, path: str = GEMINI_PATH, body: bytes = DEFAULT_BODY, resp_body: bytes = b'{"cached":true}') -> str:
    key = key_for(path, body)
    assert rig.engine.store(key, make_response(200, resp_body), ttl_ms=60_000)
    rig.engine.calls.clear()
    return key


def newest_log(rig):
    return rig.log.snapshot()[0]


@pytest.mark.parametrize("mode", ["bogus", "AUTO2", "auto,replay", "replayy", "refresh!"])
def test_invalid_mode_is_400_and_touches_nothing(rig, mode):
    resp = rig.send(mode=mode)
    assert resp.status == 400
    assert response_json(resp) == {"error": "invalid_replay_mode"}
    assert rig.engine.calls == []
    assert rig.upstream.calls == []


@pytest.mark.parametrize("mode", ["auto", "refresh", "bypass", "replay", "REPLAY", "Bypass", "Refresh", "AUTO"])
def test_valid_modes_are_accepted_case_insensitively(rig, mode):
    seed(rig)
    assert rig.send(mode=mode).status == 200


def test_default_mode_is_auto(rig):
    resp = rig.send()
    assert resp.status == 200
    assert header(resp, "x-replay-cache") == "MISS"
    assert newest_log(rig).mode == "auto"


def test_unroutable_path_is_404_with_path_without_query(rig):
    resp = rig.send(path="/v1/models/x:generateContent?alt=json")
    assert resp.status == 404
    assert response_json(resp) == {"error": "unroutable_path", "path": "/v1/models/x:generateContent"}
    assert rig.upstream.calls == [] and rig.engine.calls == []


def test_unknown_path_is_404(rig):
    resp = rig.send("GET", "/nope")
    assert resp.status == 404
    assert response_json(resp) == {"error": "unroutable_path", "path": "/nope"}


def test_missing_key_is_401(rig):
    resp = rig.send(api_key=None)
    assert resp.status == 401
    assert response_json(resp) == {"error": "missing_api_key"}
    assert rig.upstream.calls == [] and rig.engine.calls == []


def test_authorization_without_bearer_scheme_is_not_a_key(rig):
    resp = rig.send(api_key=None, headers={"authorization": "Basic Zm9vOmJhcg=="})
    assert resp.status == 401
    assert response_json(resp) == {"error": "missing_api_key"}


def test_bearer_key_is_accepted_and_used_in_cache_key(rig):
    resp = rig.send(api_key="bearer-key", bearer=True)
    assert resp.status == 200
    assert header(resp, "x-replay-key") == key_for(api_key="bearer-key")


def test_goog_key_is_accepted_and_used_in_cache_key(rig):
    resp = rig.send(api_key="goog-key")
    assert resp.status == 200
    assert header(resp, "x-replay-key") == key_for(api_key="goog-key")


def test_bearer_wins_over_goog_header(rig):
    resp = rig.send(api_key="bearer-key", bearer=True, headers={"x-goog-api-key": "goog-key"})
    assert resp.status == 200
    assert header(resp, "x-replay-key") == key_for(api_key="bearer-key")
    assert header(resp, "x-replay-key") != key_for(api_key="goog-key")


@pytest.mark.parametrize("ttl", ["abc", "0", "-5", "1.5", "1e3", "10s", "0x10"])
def test_invalid_ttl_is_400(rig, ttl):
    resp = rig.send(ttl=ttl)
    assert resp.status == 400
    assert response_json(resp) == {"error": "invalid_replay_ttl"}
    assert rig.upstream.calls == [] and rig.engine.calls == []


def test_default_ttl_comes_from_config_in_milliseconds(rig):
    rig.send()
    assert rig.engine.calls_named("get_or_load")[0]["ttl_ms"] == 3600 * 1000


def test_custom_default_ttl_from_config():
    rig = make_rig(default_ttl_s=90)
    rig.send()
    assert rig.engine.calls_named("get_or_load")[0]["ttl_ms"] == 90_000


def test_ttl_header_is_passed_as_ttl_ms_in_auto(rig):
    rig.send(ttl=7)
    assert rig.engine.calls_named("get_or_load")[0]["ttl_ms"] == 7_000


def test_ttl_header_is_passed_as_ttl_ms_in_refresh(rig):
    rig.send(mode="refresh", ttl="12")
    assert rig.engine.calls_named("store")[0]["ttl_ms"] == 12_000


@pytest.mark.parametrize(
    "method, path, mode, ttl",
    [
        ("POST", GEMINI_PATH, "bypass", "0"),
        ("POST", GEMINI_PATH, "replay", "abc"),
        ("POST", GEMINI_PATH, "refresh", "-1"),
        ("GET", "/v1beta/models", "replay", "x"),
        ("POST", SSE_PATH, "replay", "x"),
    ],
)
def test_ttl_is_validated_in_every_mode_and_before_replay_412(rig, method, path, mode, ttl):
    resp = rig.send(method, path, mode=mode, ttl=ttl)
    assert resp.status == 400
    assert response_json(resp) == {"error": "invalid_replay_ttl"}


def test_mode_error_precedes_routing_error(rig):
    resp = rig.send(path="/nope", mode="bogus", api_key=None, ttl="x")
    assert resp.status == 400 and response_json(resp) == {"error": "invalid_replay_mode"}


def test_routing_error_precedes_missing_key(rig):
    resp = rig.send(path="/nope", api_key=None, ttl="x")
    assert resp.status == 404


def test_missing_key_precedes_invalid_ttl(rig):
    resp = rig.send(api_key=None, ttl="x")
    assert resp.status == 401


def test_auto_miss_then_hit(rig):
    first = rig.send()
    assert first.status == 200
    assert header(first, "x-replay-cache") == "MISS"
    assert header(first, "x-replay-key") == key_for()
    assert response_json(first) == {"call": 1}
    assert rig.upstream.call_count == 1

    second = rig.send()
    assert second.status == 200
    assert header(second, "x-replay-cache") == "HIT"
    assert header(second, "x-replay-key") == key_for()
    assert second.body == first.body
    assert rig.upstream.call_count == 1, "a HIT must not reach the upstream"

    assert [e.outcome for e in rig.log.snapshot()] == ["HIT", "MISS"]


def test_auto_calls_engine_get_or_load_with_cache_key(rig):
    rig.send()
    assert rig.engine.calls_named("get_or_load") == [{"key": key_for(), "ttl_ms": 3_600_000}]


def test_auto_forwards_to_resolved_upstream_url_with_method_and_body(rig):
    rig.send(path=GEMINI_PATH + "?alt=json")
    (call,) = rig.upstream.calls
    assert call.kind == "forward"
    assert call.method == "POST"
    assert call.url == UPSTREAM_BASE + GEMINI_PATH + "?alt=json"
    assert call.body == DEFAULT_BODY


def test_auto_maps_openai_path_to_upstream_prefix(rig):
    body = json_body(model="m", messages=[{"role": "user", "content": "hi"}])
    rig.send(path=OPENAI_PATH + "?x=1", body=body)
    (call,) = rig.upstream.calls
    assert call.url == UPSTREAM_BASE + "/v1beta/openai/chat/completions?x=1"


def test_auto_key_depends_on_query_string(rig):
    a = rig.send(path=GEMINI_PATH + "?v=1")
    b = rig.send(path=GEMINI_PATH + "?v=2")
    assert header(a, "x-replay-key") != header(b, "x-replay-key")
    assert rig.upstream.call_count == 2


def test_auto_different_body_is_a_different_entry(rig):
    rig.send(body={"contents": "one"})
    resp = rig.send(body={"contents": "two"})
    assert header(resp, "x-replay-cache") == "MISS"
    assert rig.upstream.call_count == 2


def test_auto_user_field_does_not_change_the_entry(rig):
    rig.send(body={"contents": "same", "user": "a"})
    resp = rig.send(body={"contents": "same", "user": "b", "metadata": {"t": 1}})
    assert header(resp, "x-replay-cache") == "HIT"
    assert rig.upstream.call_count == 1


def test_auto_coalesced_outcome_is_reported_verbatim(rig):
    from replay_cache.models import Outcome

    rig.engine.forced_outcome = Outcome.COALESCED
    resp = rig.send()
    assert header(resp, "x-replay-cache") == "COALESCED"
    assert newest_log(rig).outcome == "COALESCED"


@pytest.mark.parametrize("status", [400, 401, 404, 429, 500, 503])
def test_auto_non_200_passes_through_and_is_not_stored(rig, status):
    rig.upstream.responder = lambda call: make_response(status, b'{"error":"boom"}')
    resp = rig.send()
    assert resp.status == status
    assert resp.body == b'{"error":"boom"}'
    assert rig.engine.entries == {}
    resp2 = rig.send()
    assert resp2.status == status
    assert rig.upstream.call_count == 2, "non-200 must never be cached"


def test_upstream_content_type_is_preserved(rig):
    rig.upstream.responder = lambda call: make_response(200, b"<x/>", {"content-type": "application/xml"})
    resp = rig.send()
    assert header(resp, "content-type") == "application/xml"


def test_refresh_calls_upstream_even_when_cached_and_stores(rig):
    key = seed(rig, resp_body=b'{"old":true}')
    resp = rig.send(mode="refresh")
    assert rig.upstream.call_count == 1
    assert resp.status == 200
    assert response_json(resp) == {"call": 1}
    assert header(resp, "x-replay-cache") == "REFRESH"
    assert header(resp, "x-replay-key") == key
    assert rig.engine.calls_named("store") == [{"key": key, "ttl_ms": 3_600_000, "status": 200}]
    assert "get_or_load" not in rig.engine.names
    assert newest_log(rig).outcome == "REFRESH"
    replay = rig.send(mode="replay")
    assert response_json(replay) == {"call": 1}


def test_refresh_on_cold_cache_stores_the_response(rig):
    rig.send(mode="refresh")
    replay = rig.send(mode="replay")
    assert replay.status == 200 and header(replay, "x-replay-cache") == "HIT"


@pytest.mark.parametrize("status", [404, 429, 500])
def test_refresh_non_200_is_returned_and_old_entry_is_untouched(rig, status):
    seed(rig, resp_body=b'{"old":true}')
    rig.upstream.responder = lambda call: make_response(status, b'{"error":"upstream"}')
    resp = rig.send(mode="refresh")
    assert resp.status == status
    assert resp.body == b'{"error":"upstream"}'
    assert header(resp, "x-replay-cache") == "REFRESH"
    assert rig.engine.calls_named("store")[0]["status"] == status
    replay = rig.send(mode="replay")
    assert replay.status == 200
    assert response_json(replay) == {"old": True}


def test_bypass_makes_zero_engine_calls(rig):
    seed(rig)
    resp = rig.send(mode="bypass")
    assert rig.engine.calls == []
    assert rig.upstream.call_count == 1
    assert resp.status == 200
    assert response_json(resp) == {"call": 1}
    assert header(resp, "x-replay-cache") == "BYPASS"
    assert header(resp, "x-replay-key") == key_for()
    entry = newest_log(rig)
    assert entry.outcome == "BYPASS" and entry.mode == "bypass" and entry.key == key_for()


def test_bypass_never_stores(rig):
    rig.send(mode="bypass")
    assert rig.engine.entries == {}
    assert rig.send(mode="replay").status == 412


def test_bypass_passes_error_status_through(rig):
    rig.upstream.responder = lambda call: make_response(500, b"oops")
    resp = rig.send(mode="bypass")
    assert resp.status == 500 and resp.body == b"oops"
    assert rig.engine.calls == []


def test_replay_hit_never_calls_upstream_and_does_not_record_touch(rig):
    key = seed(rig, resp_body=b'{"cached":"yes"}')
    resp = rig.send(mode="replay")
    assert rig.upstream.calls == []
    assert resp.status == 200
    assert response_json(resp) == {"cached": "yes"}
    assert header(resp, "content-type") == "application/json"
    assert header(resp, "x-replay-cache") == "HIT"
    assert header(resp, "x-replay-key") == key
    assert rig.engine.calls == [("peek", {"key": key})]
    entry = newest_log(rig)
    assert (entry.outcome, entry.status, entry.key, entry.mode) == ("HIT", 200, key, "replay")


def test_replay_miss_is_412_with_exact_body_and_headers(rig):
    resp = rig.send(mode="replay")
    key = key_for()
    assert resp.status == 412
    assert response_json(resp) == {"error": "replay_miss", "cache_key": key, "path": GEMINI_PATH}
    assert header(resp, "x-replay-cache") == "REPLAY_MISS"
    assert header(resp, "x-replay-key") == key
    assert rig.upstream.calls == []
    assert rig.engine.calls == [("peek", {"key": key})]
    entry = newest_log(rig)
    assert (entry.outcome, entry.status, entry.key) == ("REPLAY_MISS", 412, key)


def test_replay_miss_body_path_for_query_request(rig):
    resp = rig.send(path=GEMINI_PATH + "?alt=json", mode="replay")
    body = response_json(resp)
    assert resp.status == 412
    assert body["error"] == "replay_miss"
    assert body["cache_key"] == key_for(GEMINI_PATH + "?alt=json")
    assert body["path"].split("?")[0] == GEMINI_PATH


def test_replay_miss_after_non_matching_request(rig):
    seed(rig, body=json_body(contents="other"))
    assert rig.send(mode="replay").status == 412
    assert rig.upstream.calls == []


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"method": "GET", "path": "/v1beta/models"},
        {"method": "PUT"},
        {"method": "DELETE", "path": "/v1beta/models/x"},
        {"path": STREAM_PATH},
        {"path": SSE_PATH},
        {"path": OPENAI_PATH, "body": OPENAI_STREAM_BODY},
    ],
    ids=["GET", "PUT", "DELETE", "streamGenerateContent", "alt=sse", "stream-true-body"],
)
def test_uncacheable_requests_in_replay_mode_are_412_without_key(rig, request_kwargs):
    kwargs = dict(request_kwargs)
    method = kwargs.pop("method", "POST")
    path = kwargs.pop("path", GEMINI_PATH)
    resp = rig.send(method, path, mode="replay", **kwargs)
    assert resp.status == 412
    body = response_json(resp)
    assert body["error"] == "replay_miss"
    assert body["cache_key"] is None
    assert body["path"].split("?")[0] == path.split("?")[0]
    assert header(resp, "x-replay-cache") == "REPLAY_MISS"
    assert header(resp, "x-replay-key") is None
    assert rig.upstream.calls == []
    assert rig.engine.calls == []
    entry = newest_log(rig)
    assert (entry.outcome, entry.status, entry.key) == ("REPLAY_MISS", 412, None)


@pytest.mark.parametrize("mode", [None, "auto", "refresh", "bypass"])
@pytest.mark.parametrize(
    "path, body",
    [
        (STREAM_PATH, DEFAULT_BODY),
        (SSE_PATH, DEFAULT_BODY),
        (OPENAI_PATH, OPENAI_STREAM_BODY),
    ],
    ids=["streamGenerateContent", "alt=sse", "stream-true-body"],
)
def test_streaming_requests_bypass_the_engine_and_are_relayed(rig, mode, path, body):
    resp = rig.send(path=path, body=body, mode=mode)
    assert resp.status == 200
    assert resp.stream is not None, "streaming responses are relayed through GatewayResponse.stream"
    assert b"".join(resp.stream) == b"data: one\n\ndata: two\n\n"
    assert header(resp, "content-type") == "text/event-stream"
    assert header(resp, "x-replay-cache") == "BYPASS"
    assert header(resp, "x-replay-key") is None
    assert rig.engine.calls == []
    (call,) = rig.upstream.calls
    assert call.kind == "open_stream"
    assert call.body == body
    entry = newest_log(rig)
    assert (entry.outcome, entry.status, entry.key) == ("BYPASS", 200, None)


def test_streaming_upstream_error_status_is_relayed_and_not_stored(rig):
    rig.upstream.stream_status = 429
    rig.upstream.stream_chunks = [b'{"error":"slow down"}']
    resp = rig.send(path=STREAM_PATH)
    assert resp.status == 429
    assert response_bytes(resp) == b'{"error":"slow down"}'
    assert rig.engine.calls == []


@pytest.mark.parametrize("mode", [None, "refresh", "bypass"])
def test_get_requests_bypass_the_engine(rig, mode):
    resp = rig.send("GET", "/v1beta/models", mode=mode)
    assert resp.status == 200
    assert response_bytes(resp) == b'{"call": 1}'
    assert header(resp, "x-replay-cache") == "BYPASS"
    assert header(resp, "x-replay-key") is None
    assert rig.engine.calls == []
    (call,) = rig.upstream.calls
    assert call.method == "GET"
    assert call.url == UPSTREAM_BASE + "/v1beta/models"
    entry = newest_log(rig)
    assert (entry.outcome, entry.key, entry.method) == ("BYPASS", None, "GET")


def test_non_streaming_control_is_cacheable(rig):
    body = json_body(model="m", stream=False, messages=[{"role": "user", "content": "hi"}])
    resp = rig.send(path=OPENAI_PATH, body=body)
    assert header(resp, "x-replay-cache") == "MISS"
    assert rig.engine.names == ["get_or_load"]
    assert rig.upstream.calls[0].kind == "forward"
    assert resp.stream is None


def test_upstream_headers_copy_content_type_and_accept_force_identity_encoding(rig):
    rig.send(
        headers={
            "content-type": "application/json; charset=utf-8",
            "accept": "application/json",
            "accept-encoding": "gzip, br",
            "x-replay-mode": "auto",
            "x-replay-ttl": "30",
            "x-replay-trace": "abc",
            "user-agent": "tests",
        },
        mode="auto",
        ttl=30,
    )
    (call,) = rig.upstream.calls
    assert call.headers["content-type"] == "application/json; charset=utf-8"
    assert call.headers["accept"] == "application/json"
    assert call.headers["accept-encoding"] == "identity"
    assert [k for k in call.headers if k.startswith("x-replay-")] == []


@pytest.mark.parametrize("mode", ["auto", "refresh", "bypass"])
def test_no_replay_headers_are_forwarded_in_any_mode(rig, mode):
    rig.send(mode=mode, ttl=10, headers={"x-replay-custom": "1"})
    assert [k for k in rig.upstream.calls[0].headers if k.startswith("x-replay-")] == []
    assert rig.upstream.calls[0].headers["accept-encoding"] == "identity"


def test_streaming_request_headers_follow_the_same_rules(rig):
    rig.send(path=STREAM_PATH, headers={"accept-encoding": "gzip", "x-replay-mode": "bypass"}, mode="bypass")
    (call,) = rig.upstream.calls
    assert call.headers["accept-encoding"] == "identity"
    assert [k for k in call.headers if k.startswith("x-replay-")] == []


def test_goog_credential_is_forwarded_as_sent_when_no_upstream_key(rig):
    rig.send(api_key="client-key")
    (call,) = rig.upstream.calls
    assert call.headers["x-goog-api-key"] == "client-key"


def test_bearer_credential_is_forwarded_as_sent_when_no_upstream_key(rig):
    rig.send(api_key="client-key", bearer=True)
    (call,) = rig.upstream.calls
    assert call.headers["authorization"] == "Bearer client-key"


def test_upstream_key_replaces_goog_credential():
    rig = make_rig(upstream_api_key="UPSTREAM-SECRET")
    resp = rig.send(api_key="client-key")
    (call,) = rig.upstream.calls
    assert call.headers["x-goog-api-key"] == "UPSTREAM-SECRET"
    assert "authorization" not in call.headers
    assert all("client-key" not in v for v in call.headers.values())
    assert header(resp, "x-replay-key") == key_for(api_key="client-key"), "cache key still uses the client key"


def test_upstream_key_replaces_bearer_credential():
    rig = make_rig(upstream_api_key="UPSTREAM-SECRET")
    resp = rig.send(api_key="client-key", bearer=True)
    (call,) = rig.upstream.calls
    assert call.headers["authorization"] == "Bearer UPSTREAM-SECRET"
    assert call.headers["x-goog-api-key"] == "UPSTREAM-SECRET"
    assert all("client-key" not in v for v in call.headers.values())
    assert header(resp, "x-replay-key") == key_for(api_key="client-key")


def test_upstream_key_replaces_credential_for_streaming_requests():
    rig = make_rig(upstream_api_key="UPSTREAM-SECRET")
    rig.send(path=STREAM_PATH, api_key="client-key")
    (call,) = rig.upstream.calls
    assert call.headers["x-goog-api-key"] == "UPSTREAM-SECRET"
    assert all("client-key" not in v for v in call.headers.values())


def test_response_headers_include_cache_outcome_and_key(rig):
    resp = rig.send()
    assert header(resp, "content-type") == "application/json"
    assert header(resp, "x-replay-cache") == "MISS"
    assert type(header(resp, "x-replay-cache")) is str
    assert header(resp, "x-replay-key") == key_for()
    assert isinstance(resp.headers, dict)


def test_upstream_response_headers_other_than_content_type_are_not_required(rig):
    rig.upstream.responder = lambda call: make_response(200, b"{}", {"content-type": "application/json", "x-upstream": "1"})
    resp = rig.send()
    assert header(resp, "content-type") == "application/json"


@pytest.mark.parametrize("mode", [None, "refresh", "bypass"])
def test_upstream_error_is_502_and_logged_as_error(rig, mode):
    from replay_cache.upstream import UpstreamError

    rig.upstream.error = UpstreamError("connection refused")
    resp = rig.send(mode=mode)
    assert resp.status == 502
    body = response_json(resp)
    assert body["error"] == "upstream_unreachable"
    assert "detail" in body and "connection refused" in str(body["detail"])
    entry = newest_log(rig)
    assert (entry.outcome, entry.status) == ("ERROR", 502)
    assert rig.engine.entries == {}


def test_upstream_error_on_streaming_and_get_is_502(rig):
    from replay_cache.upstream import UpstreamError

    rig.upstream.error = UpstreamError("timed out")
    for method, path in (("POST", STREAM_PATH), ("GET", "/v1beta/models")):
        resp = rig.send(method, path)
        assert resp.status == 502
        assert response_json(resp)["error"] == "upstream_unreachable"
        assert newest_log(rig).outcome == "ERROR"


def test_upstream_error_does_not_poison_later_requests(rig):
    from replay_cache.upstream import UpstreamError

    rig.upstream.error = UpstreamError("down")
    assert rig.send().status == 502
    rig.upstream.error = None
    resp = rig.send()
    assert resp.status == 200 and header(resp, "x-replay-cache") == "MISS"


def test_every_request_appends_exactly_one_log_entry_with_right_outcome(rig):
    from replay_cache.upstream import UpstreamError

    def seeded_replay():
        return rig.send(mode="replay")

    steps = [
        # (label, action, expected status, expected outcome)
        ("auto miss", lambda: rig.send(path=GEMINI_PATH + "?x=1"), 200, "MISS"),
        ("auto hit", lambda: rig.send(path=GEMINI_PATH + "?x=1"), 200, "HIT"),
        ("bypass", lambda: rig.send(mode="bypass"), 200, "BYPASS"),
        ("refresh", lambda: rig.send(mode="refresh"), 200, "REFRESH"),
        ("replay hit", seeded_replay, 200, "HIT"),
        ("replay miss", lambda: rig.send(mode="replay", body={"other": 1}), 412, "REPLAY_MISS"),
        ("replay uncacheable", lambda: rig.send("GET", "/v1beta/models", mode="replay"), 412, "REPLAY_MISS"),
        ("invalid mode", lambda: rig.send(mode="bogus"), 400, "REJECTED"),
        ("unroutable", lambda: rig.send(path="/v1/models/x:generateContent?q=1"), 404, "REJECTED"),
        ("missing key", lambda: rig.send(api_key=None), 401, "REJECTED"),
        ("invalid ttl", lambda: rig.send(ttl="0"), 400, "REJECTED"),
        ("get bypass", lambda: rig.send("GET", "/v1beta/models"), 200, "BYPASS"),
        ("stream bypass", lambda: rig.send(path=STREAM_PATH), 200, "BYPASS"),
        ("upstream error", None, 502, "ERROR"),
    ]
    for count, (label, action, status, outcome) in enumerate(steps, start=1):
        if action is None:
            rig.upstream.error = UpstreamError("down")
            action = lambda: rig.send(body={"fresh": "body"})  # noqa: E731
        resp = action()
        entries = rig.log.snapshot()
        assert len(entries) == count, f"{label}: expected exactly one new log entry, have {len(entries)} vs {count}"
        newest = entries[0]
        assert resp.status == status, label
        assert newest.status == status, label
        assert newest.outcome == outcome, label
        assert "?" not in newest.path, f"{label}: logged path must not contain the query string: {newest.path}"
        assert newest.ts_ms == T0, label
        assert newest.latency_ms >= 0, label


def test_log_entry_fields_for_a_simple_request(rig):
    rig.send(path=GEMINI_PATH + "?alt=json")
    entry = newest_log(rig)
    assert entry.method == "POST"
    assert entry.path == GEMINI_PATH
    assert entry.mode == "auto"
    assert entry.outcome == "MISS"
    assert entry.status == 200
    assert entry.key == key_for(GEMINI_PATH + "?alt=json")
    assert isinstance(entry.latency_ms, float) or isinstance(entry.latency_ms, int)


def test_rejected_requests_have_no_key_in_log(rig):
    rig.send(api_key=None)
    rig.send(mode="bogus")
    rig.send(path="/nope")
    assert [e.key for e in rig.log.snapshot()] == [None, None, None]
    assert [e.outcome for e in rig.log.snapshot()] == ["REJECTED"] * 3


def test_body_bytes_are_forwarded_verbatim(rig):
    raw = b'{ "contents" :  "spaced  out" , "user":"u" }'
    rig.send(body=raw)
    assert rig.upstream.calls[0].body == raw
    assert json.loads(rig.upstream.calls[0].body)["user"] == "u", "noise fields are only ignored for the key"
