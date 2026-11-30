from __future__ import annotations

import http.client
from dataclasses import dataclass
from typing import Iterator, Mapping
from urllib.parse import urlsplit

from .models import HttpResponse

_DROPPED_RESPONSE_HEADERS = frozenset({"transfer-encoding", "connection", "keep-alive"})
_CHUNK = 64 * 1024


class UpstreamError(Exception):
    pass


@dataclass
class StreamingResponse:
    status: int
    headers: Mapping[str, str]
    chunks: Iterator[bytes]


def _lower_headers(pairs) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, value in pairs:
        name = name.lower()
        if name in _DROPPED_RESPONSE_HEADERS:
            continue
        out[name] = f"{out[name]}, {value}" if name in out else value
    return out


class UpstreamClient:
    def __init__(self, timeout_s: float = 60.0):
        self.timeout_s = timeout_s

    def _connect(self, method: str, url: str, headers: Mapping[str, str], body: bytes):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise UpstreamError(f"unsupported upstream URL: {url!r}")
        cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        conn = cls(parts.hostname, parts.port, timeout=self.timeout_s)
        try:
            conn.request(method, target, body=body or None, headers=dict(headers))
            return conn, conn.getresponse()
        except (OSError, http.client.HTTPException, ValueError) as exc:
            conn.close()
            raise UpstreamError(f"{type(exc).__name__}: {exc}") from exc

    def forward(self, method: str, url: str, headers: Mapping[str, str], body: bytes) -> HttpResponse:
        conn, resp = self._connect(method, url, headers, body)
        try:
            data = resp.read()
            return HttpResponse(status=resp.status, headers=_lower_headers(resp.getheaders()), body=data)
        except (OSError, http.client.HTTPException) as exc:
            raise UpstreamError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            conn.close()

    def open_stream(self, method: str, url: str, headers: Mapping[str, str], body: bytes) -> StreamingResponse:
        conn, resp = self._connect(method, url, headers, body)

        def chunks() -> Iterator[bytes]:
            try:
                while True:
                    block = resp.read1(_CHUNK)
                    if not block:
                        return
                    yield block
            except (OSError, http.client.HTTPException) as exc:
                raise UpstreamError(f"{type(exc).__name__}: {exc}") from exc
            finally:
                conn.close()

        return StreamingResponse(status=resp.status, headers=_lower_headers(resp.getheaders()), chunks=chunks())
