from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Callable, Iterator, Mapping

from .config import Config
from .keys import cache_key
from .models import HttpResponse, Outcome, now_ms
from .request_log import RequestLog, RequestLogEntry
from .routing import is_streaming, resolve_upstream
from .upstream import UpstreamError

MODES = ("auto", "refresh", "bypass", "replay")


@dataclass(frozen=True)
class GatewayRequest:
    method: str
    path: str  # includes the query string
    headers: Mapping[str, str]  # lowercase names
    body: bytes


@dataclass
class GatewayResponse:
    status: int
    headers: dict[str, str]
    body: bytes = b""
    stream: Iterator[bytes] | None = None


def json_response(status: int, payload: object, headers: dict[str, str] | None = None) -> GatewayResponse:
    hdrs = {"content-type": "application/json"}
    hdrs.update(headers or {})
    return GatewayResponse(status, hdrs, json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def _parse_ttl_s(raw: str) -> int | None:
    raw = raw.strip()
    if not (raw.isascii() and raw.isdigit()):
        return None
    value = int(raw)
    return value if value > 0 else None


def _client_credential(headers: Mapping[str, str]) -> str | None:
    auth = headers.get("authorization", "")
    scheme, _, token = auth.partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        return token.strip()
    key = headers.get("x-goog-api-key", "").strip()
    return key or None


class Gateway:
    def __init__(
        self,
        config: Config,
        engine,
        upstream,
        request_log: RequestLog,
        clock: Callable[[], int] = now_ms,
    ):
        self.config = config
        self.engine = engine
        self.upstream = upstream
        self.request_log = request_log
        self.clock = clock

    def handle(self, req: GatewayRequest) -> GatewayResponse:
        started = time.perf_counter()
        raw_mode = req.headers.get("x-replay-mode")
        mode = "auto" if raw_mode is None else raw_mode.strip().lower()
        key: str | None = None
        try:
            resp, outcome, key = self._dispatch(req, mode)
        except UpstreamError as exc:
            resp, outcome = json_response(502, {"error": "upstream_unreachable", "detail": str(exc)}), "ERROR"
        except Exception as exc:  # noqa: BLE001 - a bug must not kill the connection silently
            resp, outcome = json_response(500, {"error": "internal_error", "detail": repr(exc)}), "ERROR"
        self.request_log.append(
            RequestLogEntry(
                ts_ms=self.clock(),
                method=req.method,
                path=req.path.split("?", 1)[0],
                mode=mode,
                outcome=outcome,
                status=resp.status,
                key=key,
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        )
        return resp

    def _dispatch(self, req: GatewayRequest, mode: str) -> tuple[GatewayResponse, str, str | None]:
        path_only = req.path.split("?", 1)[0]

        if mode not in MODES:
            return json_response(400, {"error": "invalid_replay_mode"}), "REJECTED", None
        url = resolve_upstream(req.path, self.config.upstream_base)
        if url is None:
            return json_response(404, {"error": "unroutable_path", "path": path_only}), "REJECTED", None
        api_key = _client_credential(req.headers)
        if api_key is None:
            return json_response(401, {"error": "missing_api_key"}), "REJECTED", None
        ttl_s = self.config.default_ttl_s
        if "x-replay-ttl" in req.headers:
            parsed = _parse_ttl_s(req.headers["x-replay-ttl"])
            if parsed is None:
                return json_response(400, {"error": "invalid_replay_ttl"}), "REJECTED", None
            ttl_s = parsed
        ttl_ms = ttl_s * 1000

        streaming = is_streaming(req.path, req.body)
        if req.method != "POST" or streaming:
            if mode == "replay":
                return self._with_meta(self._replay_miss(None, path_only), "REPLAY_MISS", None), "REPLAY_MISS", None
            return self._bypass(req, url, streaming, None), "BYPASS", None

        key = cache_key(api_key, req.path, req.body)
        if mode == "bypass":
            return self._bypass(req, url, False, key), "BYPASS", key
        if mode == "replay":
            entry = self.engine.peek(key)
            if entry is None:
                return self._with_meta(self._replay_miss(key, path_only), "REPLAY_MISS", key), "REPLAY_MISS", key
            return self._cached(entry.response, "HIT", key), "HIT", key
        if mode == "refresh":
            response = self._forward(req, url)
            self.engine.store(key, response, ttl_ms=ttl_ms)
            return self._cached(response, "REFRESH", key), "REFRESH", key
        response, outcome = self.engine.get_or_load(
            key, lambda: self._forward(req, url), ttl_ms=ttl_ms
        )
        label = outcome.value if isinstance(outcome, Outcome) else str(outcome)
        return self._cached(response, label, key), label, key

    def _upstream_headers(self, req: GatewayRequest) -> dict[str, str]:
        out: dict[str, str] = {"accept-encoding": "identity"}
        for name in ("content-type", "accept"):
            if name in req.headers:
                out[name] = req.headers[name]
        override = self.config.upstream_api_key
        if override:
            out["x-goog-api-key"] = override
            if "authorization" in req.headers:
                out["authorization"] = f"Bearer {override}"
        else:
            for name in ("x-goog-api-key", "authorization"):
                if name in req.headers:
                    out[name] = req.headers[name]
        return out

    def _forward(self, req: GatewayRequest, url: str) -> HttpResponse:
        return self.upstream.forward(req.method, url, self._upstream_headers(req), req.body)

    def _bypass(
        self, req: GatewayRequest, url: str, streaming: bool, key: str | None
    ) -> GatewayResponse:
        headers = self._upstream_headers(req)
        if streaming:
            sr = self.upstream.open_stream(req.method, url, headers, req.body)
            out = {"content-type": sr.headers["content-type"]} if "content-type" in sr.headers else {}
            out["x-replay-cache"] = "BYPASS"
            return GatewayResponse(sr.status, out, stream=sr.chunks)
        response = self.upstream.forward(req.method, url, headers, req.body)
        return self._cached(response, "BYPASS", key)

    @staticmethod
    def _cached(response: HttpResponse, label: str, key: str | None) -> GatewayResponse:
        headers: dict[str, str] = {}
        if "content-type" in response.headers:
            headers["content-type"] = response.headers["content-type"]
        headers["x-replay-cache"] = label
        if key is not None:
            headers["x-replay-key"] = key
        return GatewayResponse(response.status, headers, response.body)

    @staticmethod
    def _replay_miss(key: str | None, path: str) -> GatewayResponse:
        return json_response(412, {"error": "replay_miss", "cache_key": key, "path": path})

    @staticmethod
    def _with_meta(resp: GatewayResponse, label: str, key: str | None) -> GatewayResponse:
        resp.headers["x-replay-cache"] = label
        if key is not None:
            resp.headers["x-replay-key"] = key
        return resp
