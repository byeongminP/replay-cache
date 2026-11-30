from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

_OPENAI_PATHS = frozenset({"/v1/chat/completions", "/v1/embeddings"})


def resolve_upstream(path_and_query: str, upstream_base: str) -> str | None:
    base = upstream_base.rstrip("/")
    path = path_and_query.split("?", 1)[0]
    if path == "/v1beta" or path.startswith("/v1beta/"):
        return base + path_and_query
    if path in _OPENAI_PATHS:
        return base + "/v1beta/openai/" + path_and_query[len("/v1/") :]
    return None


def is_streaming(path_and_query: str, body: bytes) -> bool:
    parts = urlsplit(path_and_query)
    if ":streamGenerateContent" in parts.path:
        return True
    if "sse" in parse_qs(parts.query).get("alt", []):
        return True
    if body:
        try:
            parsed = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return False
        return isinstance(parsed, dict) and parsed.get("stream") is True
    return False
