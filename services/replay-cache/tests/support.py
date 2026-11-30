"""Code under test is imported lazily inside functions so collecting a test module cannot fail on ImportError."""

from __future__ import annotations

import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple

SERVICE_DIR = Path(__file__).resolve().parents[1]
PACKAGE_DIR = SERVICE_DIR / "replay_cache"

T0 = 1_700_000_000_000

GEMINI_PATH = "/v1beta/models/gemini-x:generateContent"
UPSTREAM_BASE = "http://upstream.test"


def json_body(**kw: Any) -> bytes:
    return json.dumps(kw).encode("utf-8")


DEFAULT_BODY = json_body(contents=[{"role": "user", "parts": [{"text": "hello"}]}])


ADMIN_TOKEN = "test-admin-token"
ADMIN = {"authorization": f"Bearer {ADMIN_TOKEN}"}


def make_config(**overrides: Any):
    from replay_cache.config import Config

    fields: dict[str, Any] = dict(
        host="127.0.0.1",
        port=0,
        wal_path="/nonexistent-dir/replay.wal",
        capacity=8,
        default_ttl_s=3600,
        upstream_base=UPSTREAM_BASE,
        upstream_api_key=None,
        allow_crash=False,
        admin_token=ADMIN_TOKEN,
        request_log_size=100,
        upstream_timeout_s=5.0,
    )
    fields.update(overrides)
    return Config(**fields)


def make_request(
    method: str = "POST",
    path: str = GEMINI_PATH,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | dict | None = None,
    api_key: str | None = "client-key",
    bearer: bool = False,
    mode: str | None = None,
    ttl: str | int | None = None,
):
    """``body=None`` means the default JSON body for POST, empty otherwise."""
    from replay_cache.gateway import GatewayRequest

    if body is None:
        body = DEFAULT_BODY if method == "POST" else b""
    elif isinstance(body, dict):
        body = json.dumps(body).encode("utf-8")
    hdrs: dict[str, str] = {}
    if body:
        hdrs["content-type"] = "application/json"
    if api_key is not None:
        if bearer:
            hdrs["authorization"] = f"Bearer {api_key}"
        else:
            hdrs["x-goog-api-key"] = api_key
    if mode is not None:
        hdrs["x-replay-mode"] = mode
    if ttl is not None:
        hdrs["x-replay-ttl"] = str(ttl)
    for k, v in (headers or {}).items():
        hdrs[k.lower()] = v
    return GatewayRequest(method=method, path=path, headers=hdrs, body=bytes(body))


def make_response(status: int = 200, body: bytes = b'{"ok":true}', headers: dict[str, str] | None = None):
    from replay_cache.models import HttpResponse

    hdrs = {"content-type": "application/json"} if headers is None else dict(headers)
    return HttpResponse(status=status, headers=hdrs, body=body)


def make_entry(
    key: str,
    *,
    created_at_ms: int = 1_000,
    expires_at_ms: int = 1_000_000,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
):
    from replay_cache.models import CacheEntry

    resp = make_response(200, key.encode() if body is None else body, headers)
    return CacheEntry(key=key, response=resp, created_at_ms=created_at_ms, expires_at_ms=expires_at_ms)


def make_put(key: str, **kw: Any):
    from replay_cache.records import PutRecord

    return PutRecord(entry=make_entry(key, **kw))


class FakeClock:

    def __init__(self, start: int = T0):
        self._now = start
        self._lock = threading.Lock()

    def __call__(self) -> int:
        with self._lock:
            return self._now

    def advance(self, ms: int) -> int:
        with self._lock:
            self._now += ms
            return self._now

    def set(self, ms: int) -> None:
        with self._lock:
            self._now = ms


class StubRequest(NamedTuple):
    method: str
    path: str
    headers: dict[str, str]  # lowercase names
    body: bytes


def _default_stub_responder(method: str, path: str, headers: dict[str, str], body: bytes):
    return 200, {"Content-Type": "application/json"}, b'{"stub":true}'


class StubUpstream:
    """A responder ``body`` may be bytes or an iterable of chunks (sent without Content-Length, then connection closed)."""

    def __init__(self, responder: Callable[..., tuple] | None = None, *, delay_s: float = 0.0):
        self.requests: list[StubRequest] = []
        self.responder = responder or _default_stub_responder
        self.delay_s = delay_s
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                headers = {k.lower(): v for k, v in self.headers.items()}
                with outer._lock:
                    outer.requests.append(StubRequest(self.command, self.path, headers, raw))
                if outer.delay_s:
                    time.sleep(outer.delay_s)
                status, rheaders, rbody = outer.responder(self.command, self.path, headers, raw)
                try:
                    self.send_response(status)
                    for k, v in rheaders.items():
                        self.send_header(k, v)
                    if isinstance(rbody, (bytes, bytearray)):
                        if not any(k.lower() == "content-length" for k in rheaders):
                            self.send_header("Content-Length", str(len(rbody)))
                        self.end_headers()
                        self.wfile.write(bytes(rbody))
                    else:
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for chunk in rbody:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass

            do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _serve

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.requests)

    def __enter__(self) -> "StubUpstream":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


class FakeEngine:
    """``entries`` is ordered LRU -> MRU; ``calls`` omits the loader."""

    def __init__(self, clock: Callable[[], int] | None = None, *, capacity: int = 1024):
        self.clock = clock or (lambda: T0)
        self.capacity = capacity
        self.entries: dict[str, Any] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.forced_outcome = None
        self.stats_value = None
        self.snapshot_value = None
        self.compaction_value = None
        self.closed = False
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def calls_named(self, name: str) -> list[dict[str, Any]]:
        return [args for n, args in self.calls if n == name]

    def _live(self, key: str):
        entry = self.entries.get(key)
        if entry is not None and entry.expires_at_ms <= self.clock():
            del self.entries[key]
            return None
        if entry is not None:
            del self.entries[key]
            self.entries[key] = entry
        return entry

    def _put(self, key: str, response, ttl_ms: int) -> None:
        from replay_cache.models import CacheEntry

        now = self.clock()
        self.entries.pop(key, None)
        self.entries[key] = CacheEntry(key=key, response=response, created_at_ms=now, expires_at_ms=now + ttl_ms)
        while len(self.entries) > self.capacity:
            del self.entries[next(iter(self.entries))]

    def peek(self, key: str):
        with self._lock:
            self.calls.append(("peek", {"key": key}))
            entry = self.entries.get(key)
            if entry is None or entry.expires_at_ms <= self.clock():
                return None
            return entry

    def get_or_load(self, key: str, loader: Callable[[], Any], *, ttl_ms: int):
        from replay_cache.models import Outcome

        with self._lock:
            self.calls.append(("get_or_load", {"key": key, "ttl_ms": ttl_ms}))
            entry = self._live(key)
            if entry is not None:
                self.hits += 1
                return entry.response, (self.forced_outcome or Outcome.HIT)
        response = loader()
        with self._lock:
            self.misses += 1
            if response.status == 200:
                self._put(key, response, ttl_ms)
        return response, (self.forced_outcome or Outcome.MISS)

    def store(self, key: str, response, *, ttl_ms: int) -> bool:
        with self._lock:
            self.calls.append(("store", {"key": key, "ttl_ms": ttl_ms, "status": response.status}))
            if response.status != 200:
                return False
            self._put(key, response, ttl_ms)
            return True

    def delete(self, key: str) -> bool:
        with self._lock:
            self.calls.append(("delete", {"key": key}))
            return self.entries.pop(key, None) is not None

    def clear(self) -> int:
        with self._lock:
            self.calls.append(("clear", {}))
            n = len(self.entries)
            self.entries.clear()
            return n

    def replace_all(self, entries) -> int:
        with self._lock:
            self.calls.append(("replace_all", {"keys": [e.key for e in entries]}))
            self.entries = {e.key: e for e in entries}
            return len(self.entries)

    def compact(self):
        from replay_cache.models import CompactionResult

        with self._lock:
            self.calls.append(("compact", {}))
            if self.compaction_value is not None:
                return self.compaction_value
            return CompactionResult(bytes_before=100, bytes_after=60, entries_written=len(self.entries))

    def snapshot(self):
        from replay_cache.models import EntryView

        with self._lock:
            self.calls.append(("snapshot", {}))
            if self.snapshot_value is not None:
                return list(self.snapshot_value)
            now = self.clock()
            return [
                EntryView(
                    key=e.key,
                    created_at_ms=e.created_at_ms,
                    expires_at_ms=e.expires_at_ms,
                    ttl_remaining_ms=max(0, e.expires_at_ms - now),
                    size_bytes=len(e.response.body),
                )
                for e in reversed(list(self.entries.values()))
            ]

    def stats(self):
        from replay_cache.models import EngineStats

        with self._lock:
            self.calls.append(("stats", {}))
            if self.stats_value is not None:
                return self.stats_value
            return EngineStats(
                size=len(self.entries),
                capacity=self.capacity,
                hits=self.hits,
                misses=self.misses,
                coalesced=0,
                evictions=0,
                expirations=0,
                inflight=0,
                wal_bytes=0,
            )

    def close(self) -> None:
        with self._lock:
            self.calls.append(("close", {}))
            self.closed = True


@dataclass
class UpstreamCall:
    kind: str  # "forward" | "open_stream"
    method: str
    url: str
    headers: dict[str, str]  # lowercased copy
    body: bytes


class FakeUpstream:
    """The default ``forward`` reply embeds the call count so a re-fetch is distinguishable."""

    def __init__(
        self,
        responder: Callable[[UpstreamCall], Any] | None = None,
        *,
        stream_chunks: Iterable[bytes] = (b"data: one\n\n", b"data: two\n\n"),
        stream_status: int = 200,
        stream_headers: dict[str, str] | None = None,
        error: Exception | None = None,
    ):
        self.responder = responder
        self.stream_chunks = list(stream_chunks)
        self.stream_status = stream_status
        self.stream_headers = {"content-type": "text/event-stream"} if stream_headers is None else stream_headers
        self.error = error
        self.calls: list[UpstreamCall] = []
        self._lock = threading.Lock()

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def _record(self, kind: str, method: str, url: str, headers, body: bytes) -> UpstreamCall:
        call = UpstreamCall(kind, method, url, {k.lower(): v for k, v in headers.items()}, bytes(body))
        with self._lock:
            self.calls.append(call)
        return call

    def forward(self, method: str, url: str, headers, body: bytes):
        call = self._record("forward", method, url, headers, body)
        if self.error is not None:
            raise self.error
        if self.responder is not None:
            return self.responder(call)
        return make_response(200, json.dumps({"call": len(self.calls)}).encode())

    def open_stream(self, method: str, url: str, headers, body: bytes):
        from replay_cache.upstream import StreamingResponse

        self._record("open_stream", method, url, headers, body)
        if self.error is not None:
            raise self.error
        return StreamingResponse(
            status=self.stream_status, headers=dict(self.stream_headers), chunks=iter(list(self.stream_chunks))
        )


@dataclass
class Rig:
    gateway: Any
    engine: FakeEngine
    upstream: FakeUpstream
    log: Any
    config: Any

    def send(self, *args: Any, **kw: Any):
        return self.gateway.handle(make_request(*args, **kw))


def make_rig(**config_overrides: Any) -> Rig:
    from replay_cache.gateway import Gateway
    from replay_cache.request_log import RequestLog

    config = make_config(**config_overrides)
    engine = FakeEngine()
    upstream = FakeUpstream()
    log = RequestLog(config.request_log_size)
    gateway = Gateway(config, engine, upstream, log, clock=lambda: T0)
    return Rig(gateway=gateway, engine=engine, upstream=upstream, log=log, config=config)


def response_bytes(resp) -> bytes:
    if getattr(resp, "stream", None) is not None:
        return b"".join(resp.stream)
    return resp.body


def response_json(resp) -> Any:
    return json.loads(resp.body)


def header(resp, name: str) -> str | None:
    lowered = {k.lower(): v for k, v in resp.headers.items()}
    return lowered.get(name.lower())


class HttpResult(NamedTuple):
    status: int
    headers: dict[str, str]  # lowercase names
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


def http_call(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 15.0,
    host: str = "127.0.0.1",
) -> HttpResult:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return HttpResult(resp.status, {k.lower(): v for k, v in resp.getheaders()}, data)
    finally:
        conn.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServedApp:

    def __init__(self, app: Any):
        self.app = app
        self.thread = threading.Thread(target=app.serve_forever, daemon=True)
        self.stopped = False

    @property
    def port(self) -> int:
        return self.app.server.server_address[1]

    def start(self) -> "ServedApp":
        self.thread.start()
        return self

    def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        self.app.shutdown()
        self.thread.join(timeout=10)
        try:
            self.app.server.server_close()
        except OSError:
            pass

    def __enter__(self) -> "ServedApp":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def run_concurrently(n: int, fn: Callable[[int], Any], *, timeout: float = 30.0) -> list[tuple[Any, BaseException | None]]:
    barrier = threading.Barrier(n)
    results: list[tuple[Any, BaseException | None]] = [(None, None)] * n

    def worker(i: int) -> None:
        try:
            barrier.wait(timeout)
            results[i] = (fn(i), None)
        except BaseException as exc:  # noqa: BLE001
            results[i] = (None, exc)

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout)
    hung = [t for t in threads if t.is_alive()]
    assert not hung, f"{len(hung)} worker thread(s) did not finish within {timeout}s (deadlock?)"
    return results


@dataclass
class EngineRig:
    engine: Any
    wal: Any
    clock: Any
    report: Any = None


def engine_lookup(engine, key: str):
    """``get_or_load`` is the only public read path; this reaches ``_lookup_locked`` for a bare hit."""
    with engine._lock:
        return engine._lookup_locked(key)


def make_engine(capacity: int = 8, *, wal_path: Path | str | None = None, clock: Callable[[], int] | None = None) -> EngineRig:
    from replay_cache.engine import CacheEngine
    from replay_cache.wal import WriteAheadLog

    clock = clock or FakeClock()
    wal = WriteAheadLog(Path(wal_path)) if wal_path is not None else None
    engine = CacheEngine(capacity=capacity, wal=wal, clock=clock)
    report = engine.recover()
    return EngineRig(engine=engine, wal=wal, clock=clock, report=report)


class Frame(NamedTuple):
    offset: int
    length: int  # total frame length including the 8-byte header
    crc: int
    payload: bytes


def read_frames(data: bytes) -> list[Frame]:
    frames: list[Frame] = []
    off = 0
    while off < len(data):
        assert len(data) - off >= 8, f"short header at offset {off}"
        plen, crc = struct.unpack(">II", data[off : off + 8])
        payload = data[off + 8 : off + 8 + plen]
        assert len(payload) == plen, f"short payload at offset {off}"
        frames.append(Frame(off, 8 + plen, crc, payload))
        off += 8 + plen
    return frames


def crc32_of(payload: bytes) -> int:
    return zlib.crc32(payload) & 0xFFFFFFFF


class ServiceProcess:

    def __init__(
        self,
        *,
        wal_path: Path,
        upstream_base: str,
        output_path: Path,
        capacity: int = 3,
        allow_crash: bool = True,
        extra_env: dict[str, str] | None = None,
    ):
        self.port = free_port()
        self.wal_path = wal_path
        self.output_path = output_path
        env = {k: v for k, v in os.environ.items() if not k.startswith("REPLAY_") and k != "GEMINI_API_KEY"}
        env.update(
            PYTHONUNBUFFERED="1",
            REPLAY_HOST="127.0.0.1",
            REPLAY_PORT=str(self.port),
            REPLAY_WAL_PATH=str(wal_path),
            REPLAY_UPSTREAM_BASE=upstream_base,
            REPLAY_CAPACITY=str(capacity),
            REPLAY_ADMIN_TOKEN=ADMIN_TOKEN,
        )
        if allow_crash:
            env["REPLAY_ALLOW_CRASH"] = "1"
        env.update(extra_env or {})
        self._out = open(output_path, "wb")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "replay_cache"],
            cwd=str(SERVICE_DIR),
            env=env,
            stdout=self._out,
            stderr=subprocess.STDOUT,
        )

    def output(self) -> str:
        return self.output_path.read_text(errors="replace")

    def wait_ready(self, timeout: float = 20.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rc = self.proc.poll()
            assert rc is None, f"service exited early (rc={rc}); output:\n{self.output()}"
            try:
                if http_call(self.port, "GET", "/__replay/health", timeout=1.0).status == 200:
                    return
            except OSError:
                pass
            time.sleep(0.05)
        raise AssertionError(f"service not ready within {timeout}s; output:\n{self.output()}")

    def call(self, method: str, path: str, **kw: Any) -> HttpResult:
        return http_call(self.port, method, path, **kw)

    def wait_exit(self, timeout: float = 10.0) -> int:
        return self.proc.wait(timeout=timeout)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._out.close()
