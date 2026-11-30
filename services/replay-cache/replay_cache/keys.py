from __future__ import annotations

import hashlib
import json

DROPPED_BODY_KEYS = frozenset({"user", "metadata", "store", "stream_options"})


def api_key_hash(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _normalized_body(body: bytes) -> object:
    raw_fallback = {"raw_sha256": hashlib.sha256(body).hexdigest()}
    if not body:
        return raw_fallback
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return raw_fallback
    if isinstance(parsed, dict):
        return {k: v for k, v in parsed.items() if k not in DROPPED_BODY_KEYS}
    return parsed


def cache_key(api_key: str, path_and_query: str, body: bytes) -> str:
    """Only top-level user/metadata/store/stream_options are ignored; nested fields stay in the key."""
    material = {"api_key_hash": api_key_hash(api_key), "body": _normalized_body(body), "path": path_and_query}
    return hashlib.sha256(_canonical(material)).hexdigest()
