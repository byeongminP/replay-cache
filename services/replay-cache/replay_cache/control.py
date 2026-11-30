from __future__ import annotations

import dataclasses
import hmac
import os
import signal
import threading
from typing import Mapping
from urllib.parse import parse_qs, urlsplit

from .config import Config
from .fixture import FixtureError
from .gateway import GatewayResponse, json_response
from .request_log import RequestLog

CRASH_DELAY_S = 0.1

_ROUTES = {
    "/__replay/health": ("GET",),
    "/__replay/stats": ("GET",),
    "/__replay/lru": ("GET",),
    "/__replay/requests": ("GET",),
    "/__replay/compact": ("POST",),
    "/__replay/clear": ("POST",),
    "/__replay/crash": ("POST",),
    "/__replay/fixture": ("GET", "POST"),
}


def _kill_self() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def _unauthorized(config: Config, headers: Mapping[str, str]) -> GatewayResponse | None:
    """None when the caller may change state. No token configured means nobody may."""
    if not config.admin_token:
        return json_response(403, {"error": "admin_disabled"})
    scheme, _, supplied = headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and hmac.compare_digest(supplied.strip().encode(), config.admin_token.encode()):
        return None
    return json_response(401, {"error": "unauthorized"}, {"www-authenticate": "Bearer"})


def handle_control(
    method: str,
    path: str,
    *,
    engine,
    request_log: RequestLog,
    config: Config,
    headers: Mapping[str, str] | None = None,
    fixture=None,
) -> GatewayResponse:
    """``headers`` have lowercase names. Every route except GET needs the admin token."""
    parts = urlsplit(path)
    route = parts.path
    if route not in _ROUTES:
        return json_response(404, {"error": "not_found"})
    if method not in _ROUTES[route]:
        return json_response(405, {"error": "method_not_allowed"})
    if method != "GET":
        denied = _unauthorized(config, headers or {})
        if denied is not None:
            return denied

    if route == "/__replay/health":
        return json_response(200, {"status": "ok"})
    if route == "/__replay/stats":
        return json_response(200, dataclasses.asdict(engine.stats()))
    if route == "/__replay/lru":
        return json_response(200, {"entries": [dataclasses.asdict(v) for v in engine.snapshot()]})
    if route == "/__replay/requests":
        limit: int | None = None
        raw = parse_qs(parts.query).get("limit", [None])[0]
        if raw is not None:
            if not (raw.isascii() and raw.isdigit()):
                return json_response(400, {"error": "invalid_limit"})
            limit = int(raw)
        return json_response(200, {"requests": [dataclasses.asdict(e) for e in request_log.snapshot(limit)]})
    if route == "/__replay/compact":
        return json_response(200, dataclasses.asdict(engine.compact()))
    if route == "/__replay/clear":
        return json_response(200, {"evicted": engine.clear()})
    if route == "/__replay/fixture":
        return _fixture(method, engine, fixture)
    if not config.allow_crash:
        return json_response(403, {"error": "crash_disabled"})
    timer = threading.Timer(CRASH_DELAY_S, _kill_self)
    timer.daemon = True
    timer.start()
    return json_response(202, {"status": "crashing"})


def _fixture(method: str, engine, fixture) -> GatewayResponse:
    if fixture is None:
        if method == "GET":
            return json_response(200, {"configured": False, "available": 0, "present": 0})
        return json_response(409, {"error": "fixture_not_configured"})
    try:
        entries = fixture.entries()
    except FixtureError as exc:
        return json_response(409, {"error": exc.code})
    if method == "POST":
        return json_response(200, {"loaded": engine.replace_all(entries)})
    keys = {e.key for e in entries}
    present = sum(1 for v in engine.snapshot() if v.key in keys and v.ttl_remaining_ms > 0)
    return json_response(200, {"configured": True, "available": len(entries), "present": present})
