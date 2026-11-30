from __future__ import annotations

import http.client
import json
import os
import threading
import time

import pytest

from support import (
    ADMIN,
    FakeEngine,
    FakeUpstream,
    StubUpstream,
    free_port,
    http_call,
    json_body,
    make_config,
    make_response,
)

PATH = "/v1beta/models/m:generateContent"
STREAM_PATH = "/v1beta/models/m:streamGenerateContent?alt=sse"
AUTH = {"x-goog-api-key": "client-key", "content-type": "application/json"}


def _build(*, engine=None, upstream=None, **config_overrides):
    from replay_cache.app import build_app

    config = make_config(host="127.0.0.1", port=0, **config_overrides)
    return build_app(
        config,
        engine=engine if engine is not None else FakeEngine(),
        upstream=upstream if upstream is not None else FakeUpstream(),
    )


def _real_upstream(stub: StubUpstream, *, timeout_s: float = 5.0, **config_overrides):
    from replay_cache.upstream import UpstreamClient

    engine = FakeEngine()
    app = _build(
        engine=engine,
        upstream=UpstreamClient(timeout_s=timeout_s),
        upstream_base=stub.url,
        upstream_timeout_s=timeout_s,
        **config_overrides,
    )
    return app, engine


def _echo(method, path, headers, body):
    return 200, {"Content-Type": "application/json"}, body


def _assert_content_length(result) -> None:
    assert "content-length" in result.headers, f"missing Content-Length: {result.headers}"
    assert int(result.headers["content-length"]) == len(result.body)


def test_build_app_exposes_documented_attributes(serve):
    from http.server import ThreadingHTTPServer

    from replay_cache.gateway import Gateway
    from replay_cache.request_log import RequestLog

    engine = FakeEngine()
    app = _build(engine=engine)
    try:
        assert isinstance(app.server, ThreadingHTTPServer)
        assert app.server.daemon_threads is True
        assert app.server.RequestHandlerClass.protocol_version == "HTTP/1.1"
        assert app.server.server_address[0] == "127.0.0.1"
        assert app.server.server_address[1] > 0, "port 0 must bind an ephemeral port"
        assert app.engine is engine
        assert isinstance(app.gateway, Gateway)
        assert isinstance(app.request_log, RequestLog)
    finally:
        app.server.server_close()


def test_control_plane_routes_over_http(serve):
    engine = FakeEngine()
    srv = serve(_build(engine=engine))
    health = http_call(srv.port, "GET", "/__replay/health")
    assert health.status == 200 and health.json() == {"status": "ok"}
    assert health.headers["content-type"].startswith("application/json")
    _assert_content_length(health)

    stats = http_call(srv.port, "GET", "/__replay/stats")
    assert stats.status == 200 and stats.json()["capacity"] == engine.capacity
    _assert_content_length(stats)

    lru = http_call(srv.port, "GET", "/__replay/lru")
    assert lru.status == 200 and lru.json() == {"entries": []}

    compact = http_call(srv.port, "POST", "/__replay/compact", headers=ADMIN, body=b"")
    assert compact.status == 200
    assert set(compact.json()) == {"bytes_before", "bytes_after", "entries_written"}
    assert engine.names.count("compact") == 1

    clear = http_call(srv.port, "POST", "/__replay/clear", headers=ADMIN, body=b"")
    assert clear.status == 200 and clear.json() == {"evicted": 0}
    assert engine.names.count("clear") == 1

    assert http_call(srv.port, "GET", "/__replay/nope").status == 404
    assert http_call(srv.port, "GET", "/__replay/nope").json() == {"error": "not_found"}
    assert http_call(srv.port, "POST", "/__replay/health", headers=ADMIN, body=b"").status == 405
    crash = http_call(srv.port, "POST", "/__replay/crash", headers=ADMIN, body=b"")
    assert crash.status == 403 and crash.json() == {"error": "crash_disabled"}
    assert http_call(srv.port, "GET", "/__replay/health").status == 200, "server must still be alive"


def test_control_plane_queries_never_reach_the_upstream(serve):
    upstream = FakeUpstream()
    srv = serve(_build(upstream=upstream))
    http_call(srv.port, "GET", "/__replay/health?x=1")
    http_call(srv.port, "GET", "/__replay/lru")
    assert upstream.calls == []


def test_request_log_visible_through_control_plane_without_query(serve):
    srv = serve(_build())
    http_call(srv.port, "POST", PATH + "?alt=json", headers=AUTH, body=json_body(contents="x"))
    http_call(srv.port, "GET", "/nope")
    reqs = http_call(srv.port, "GET", "/__replay/requests").json()["requests"]
    assert [r["path"] for r in reqs][:2] == ["/nope", PATH]
    assert [r["outcome"] for r in reqs][:2] == ["REJECTED", "MISS"]
    limited = http_call(srv.port, "GET", "/__replay/requests?limit=1").json()["requests"]
    assert len(limited) == 1 and limited[0]["path"] == "/nope"


def test_proxy_round_trip_miss_then_hit_with_correct_content_length(serve):
    upstream = FakeUpstream()
    srv = serve(_build(upstream=upstream))
    body = json_body(contents="hi")
    first = http_call(srv.port, "POST", PATH, headers=AUTH, body=body)
    assert first.status == 200
    assert first.headers["x-replay-cache"] == "MISS"
    assert len(first.headers["x-replay-key"]) == 64
    assert first.json() == {"call": 1}
    _assert_content_length(first)

    second = http_call(srv.port, "POST", PATH, headers=AUTH, body=body)
    assert second.headers["x-replay-cache"] == "HIT"
    assert second.headers["x-replay-key"] == first.headers["x-replay-key"]
    assert second.body == first.body
    _assert_content_length(second)
    assert upstream.call_count == 1


def test_gateway_rejections_have_content_length_and_json(serve):
    srv = serve(_build())
    cases = [
        (http_call(srv.port, "GET", "/nope", headers=AUTH), 404),
        (http_call(srv.port, "POST", PATH, headers={"content-type": "application/json"}, body=b"{}"), 401),
        (http_call(srv.port, "POST", PATH, headers={**AUTH, "x-replay-mode": "zzz"}, body=b"{}"), 400),
        (http_call(srv.port, "POST", PATH, headers={**AUTH, "x-replay-mode": "replay"}, body=b"{}"), 412),
    ]
    for result, status in cases:
        assert result.status == status
        _assert_content_length(result)
        assert "error" in result.json()


def test_proxy_errors_from_upstream_pass_through_with_status(serve):
    upstream = FakeUpstream(responder=lambda call: make_response(429, b'{"error":"quota"}'))
    srv = serve(_build(upstream=upstream))
    result = http_call(srv.port, "POST", PATH, headers=AUTH, body=b"{}")
    assert result.status == 429 and result.body == b'{"error":"quota"}'
    _assert_content_length(result)


def test_keep_alive_serves_two_requests_on_one_connection(serve):
    srv = serve(_build())
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
    try:
        conn.request("POST", PATH, body=json_body(contents="ka"), headers=AUTH)
        r1 = conn.getresponse()
        b1 = r1.read()
        assert r1.status == 200 and b1
        assert (r1.getheader("connection") or "").lower() != "close"
        sock1 = conn.sock
        assert sock1 is not None, "server closed the connection after the first response"

        conn.request("GET", "/__replay/health")
        r2 = conn.getresponse()
        assert json.loads(r2.read()) == {"status": "ok"}
        assert conn.sock is sock1, "the second request must reuse the same TCP connection"

        conn.request("POST", PATH, body=json_body(contents="ka"), headers=AUTH)
        r3 = conn.getresponse()
        assert r3.getheader("x-replay-cache") == "HIT"
        r3.read()
        assert conn.sock is sock1
    finally:
        conn.close()


@pytest.mark.parametrize("payload", ["json", "binary"])
def test_two_megabyte_body_round_trips_intact_through_real_upstream_client(serve, stub_upstream, payload):
    stub = stub_upstream(_echo)
    app, _ = _real_upstream(stub)
    srv = serve(app)
    if payload == "json":
        body = json.dumps({"contents": "x" * (2 * 1024 * 1024), "tag": "é✓"}).encode("utf-8")
    else:
        body = os.urandom(2 * 1024 * 1024)
    assert len(body) >= 2 * 1024 * 1024
    result = http_call(srv.port, "POST", PATH, headers=AUTH, body=body, timeout=30)
    assert result.status == 200
    assert stub.requests[0].body == body, "request body corrupted on the way upstream"
    assert result.body == body, "response body corrupted on the way back"
    _assert_content_length(result)


@pytest.mark.parametrize("method", ["GET", "PUT", "PATCH", "DELETE"])
def test_other_methods_are_proxied(serve, stub_upstream, method):
    stub = stub_upstream(lambda m, p, h, b: (200, {"Content-Type": "application/json"}, json.dumps({"m": m}).encode()))
    app, engine = _real_upstream(stub)
    srv = serve(app)
    body = b"" if method in ("GET", "DELETE") else b'{"a":1}'
    result = http_call(srv.port, method, "/v1beta/models/x?pageSize=2", headers=AUTH, body=body or None)
    assert result.status == 200
    assert result.json() == {"m": method}
    assert stub.requests[0].method == method
    assert stub.requests[0].path == "/v1beta/models/x?pageSize=2"
    assert stub.requests[0].body == body
    assert engine.calls == []


def test_accept_encoding_identity_and_headers_reach_the_stub(serve, stub_upstream):
    stub = stub_upstream()
    app, _ = _real_upstream(stub)
    srv = serve(app)
    headers = {**AUTH, "accept-encoding": "gzip, br", "accept": "application/json", "x-replay-mode": "bypass", "x-replay-ttl": "5"}
    assert http_call(srv.port, "POST", PATH, headers=headers, body=b"{}").status == 200
    seen = stub.requests[0].headers
    assert seen["accept-encoding"] == "identity"
    assert seen["accept"] == "application/json"
    assert seen["content-type"] == "application/json"
    assert seen["x-goog-api-key"] == "client-key"
    assert [k for k in seen if k.startswith("x-replay-")] == []


def test_upstream_api_key_is_substituted_on_the_wire(serve, stub_upstream):
    stub = stub_upstream()
    app, _ = _real_upstream(stub, upstream_api_key="REAL-UPSTREAM-KEY")
    srv = serve(app)
    http_call(srv.port, "POST", PATH, headers={"authorization": "Bearer client-key", "content-type": "application/json"}, body=b"{}")
    seen = stub.requests[0].headers
    assert seen["authorization"] == "Bearer REAL-UPSTREAM-KEY"
    assert seen["x-goog-api-key"] == "REAL-UPSTREAM-KEY"
    assert "client-key" not in json.dumps(seen)


def test_upstream_url_mapping_on_the_wire_for_openai_paths(serve, stub_upstream):
    stub = stub_upstream()
    app, _ = _real_upstream(stub)
    srv = serve(app)
    http_call(srv.port, "POST", "/v1/chat/completions?x=1", headers=AUTH, body=json_body(model="m", messages=[]))
    assert stub.requests[0].path == "/v1beta/openai/chat/completions?x=1"


def test_streaming_is_relayed_in_full_and_closes_the_connection(serve, stub_upstream):
    chunks = [(f"data: {i}\n\n".encode() * 50) for i in range(8)]
    stub = stub_upstream(lambda m, p, h, b: (200, {"Content-Type": "text/event-stream"}, iter(chunks)))
    app, engine = _real_upstream(stub)
    srv = serve(app)
    result = http_call(srv.port, "POST", STREAM_PATH, headers=AUTH, body=b"{}")
    assert result.status == 200
    assert result.body == b"".join(chunks)
    assert result.headers["connection"].lower() == "close"
    assert result.headers["content-type"] == "text/event-stream"
    assert result.headers["x-replay-cache"] == "BYPASS"
    assert engine.calls == []
    assert stub.requests[0].headers["accept-encoding"] == "identity"


def test_streaming_is_forwarded_incrementally_not_buffered(serve, stub_upstream):
    gate = threading.Event()

    def responder(method, path, headers, body):
        def chunks():
            yield b"data: first\n\n"
            gate.wait(15)
            yield b"data: second\n\n"

        return 200, {"Content-Type": "text/event-stream"}, chunks()

    stub = stub_upstream(responder)
    app, _ = _real_upstream(stub, timeout_s=10)
    srv = serve(app)
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=8)
    try:
        conn.request("POST", STREAM_PATH, body=b"{}", headers=AUTH)
        resp = conn.getresponse()  # headers must arrive before the upstream finished
        first = resp.read1(65536)
        assert first.startswith(b"data: first"), f"first chunk not relayed before upstream completed: {first!r}"
        gate.set()
        rest = first + resp.read()
        assert rest == b"data: first\n\ndata: second\n\n"
    finally:
        gate.set()
        conn.close()


def test_streaming_with_fake_upstream_and_stream_true_body(serve):
    upstream = FakeUpstream(stream_chunks=[b"alpha", b"beta", b"gamma"])
    srv = serve(_build(upstream=upstream))
    result = http_call(srv.port, "POST", "/v1/chat/completions", headers=AUTH, body=json_body(model="m", stream=True))
    assert result.status == 200
    assert result.body == b"alphabetagamma"
    assert result.headers["connection"].lower() == "close"


def _closed_port_url() -> str:
    return f"http://127.0.0.1:{free_port()}"


def test_connection_refused_becomes_502(serve):
    from replay_cache.upstream import UpstreamClient

    app = _build(upstream=UpstreamClient(timeout_s=3.0), upstream_base=_closed_port_url())
    srv = serve(app)
    result = http_call(srv.port, "POST", PATH, headers=AUTH, body=b"{}")
    assert result.status == 502
    body = result.json()
    assert body["error"] == "upstream_unreachable" and "detail" in body
    _assert_content_length(result)
    streamed = http_call(srv.port, "POST", STREAM_PATH, headers=AUTH, body=b"{}")
    assert streamed.status == 502
    assert http_call(srv.port, "GET", "/__replay/health").status == 200


def test_upstream_timeout_becomes_502(serve, stub_upstream):
    stub = stub_upstream(delay_s=1.5)
    app, _ = _real_upstream(stub, timeout_s=0.3)
    srv = serve(app)
    result = http_call(srv.port, "POST", PATH, headers=AUTH, body=b"{}")
    assert result.status == 502
    assert result.json()["error"] == "upstream_unreachable"


def test_shutdown_stops_serving_and_closes_engine(serve):
    engine = FakeEngine()
    srv = serve(_build(engine=engine))
    assert http_call(srv.port, "GET", "/__replay/health").status == 200
    assert not engine.closed

    srv.app.shutdown()
    srv.thread.join(timeout=10)
    assert not srv.thread.is_alive(), "serve_forever did not return after shutdown()"
    assert engine.closed
    assert engine.names.count("close") == 1
    with pytest.raises(OSError):
        http_call(srv.port, "GET", "/__replay/health", timeout=1.0)


def test_upstream_client_forward_round_trip(stub_upstream):
    from replay_cache.models import HttpResponse
    from replay_cache.upstream import UpstreamClient

    stub = stub_upstream(lambda m, p, h, b: (201, {"Content-Type": "application/json", "X-Custom-Thing": "v"}, b'{"made":1}'))
    client = UpstreamClient(timeout_s=5.0)
    resp = client.forward(
        "POST",
        stub.url + "/v1beta/x?y=1",
        {"content-type": "application/json", "x-test": "1", "accept-encoding": "identity"},
        b'{"q":"w"}',
    )
    assert isinstance(resp, HttpResponse)
    assert (resp.status, resp.body) == (201, b'{"made":1}')
    assert resp.headers["content-type"] == "application/json"
    assert resp.headers["x-custom-thing"] == "v"
    assert all(k == k.lower() for k in resp.headers), "response header names must be lowercased"
    (seen,) = stub.requests
    assert (seen.method, seen.path, seen.body) == ("POST", "/v1beta/x?y=1", b'{"q":"w"}')
    assert seen.headers["content-type"] == "application/json"
    assert seen.headers["x-test"] == "1"
    assert seen.headers["accept-encoding"] == "identity"


def test_upstream_client_returns_error_statuses_instead_of_raising(stub_upstream):
    from replay_cache.upstream import UpstreamClient

    stub = stub_upstream(lambda m, p, h, b: (429, {"Content-Type": "text/plain"}, b"slow down"))
    resp = UpstreamClient(timeout_s=5.0).forward("GET", stub.url + "/v1beta/models", {}, b"")
    assert (resp.status, resp.body) == (429, b"slow down")
    assert stub.requests[0].method == "GET" and stub.requests[0].body == b""


def test_upstream_client_default_timeout_constructor():
    from replay_cache.upstream import UpstreamClient

    UpstreamClient()
    UpstreamClient(timeout_s=1.0)


def test_upstream_client_open_stream(stub_upstream):
    from replay_cache.upstream import StreamingResponse, UpstreamClient

    chunks = [b"one-", b"two-", b"three"]
    stub = stub_upstream(lambda m, p, h, b: (200, {"Content-Type": "text/event-stream", "X-S": "1"}, iter(chunks)))
    resp = UpstreamClient(timeout_s=5.0).open_stream("POST", stub.url + "/v1beta/s?alt=sse", {"accept-encoding": "identity"}, b"{}")
    assert isinstance(resp, StreamingResponse)
    assert resp.status == 200
    assert resp.headers["content-type"] == "text/event-stream"
    assert resp.headers["x-s"] == "1"
    assert b"".join(resp.chunks) == b"".join(chunks)
    assert stub.requests[0].path == "/v1beta/s?alt=sse"


def test_upstream_client_connection_refused_raises_upstream_error():
    from replay_cache.upstream import UpstreamClient, UpstreamError

    client = UpstreamClient(timeout_s=2.0)
    url = _closed_port_url() + "/v1beta/x"
    with pytest.raises(UpstreamError):
        client.forward("POST", url, {}, b"{}")
    with pytest.raises(UpstreamError):
        list(client.open_stream("POST", url, {}, b"{}").chunks)


def test_upstream_client_timeout_raises_upstream_error(stub_upstream):
    from replay_cache.upstream import UpstreamClient, UpstreamError

    stub = stub_upstream(delay_s=1.5)
    started = time.monotonic()
    with pytest.raises(UpstreamError):
        UpstreamClient(timeout_s=0.3).forward("POST", stub.url + "/v1beta/x", {}, b"{}")
    assert time.monotonic() - started < 1.4, "the timeout must be honoured"


def test_upstream_error_is_an_exception_type():
    from replay_cache.upstream import UpstreamError

    assert issubclass(UpstreamError, Exception)
