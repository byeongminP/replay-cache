from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Union

from .models import CacheEntry, HttpResponse


@dataclass(frozen=True)
class PutRecord:
    entry: CacheEntry


@dataclass(frozen=True)
class TouchRecord:
    key: str
    ts_ms: int


@dataclass(frozen=True)
class DeleteRecord:
    key: str
    ts_ms: int


WALRecord = Union[PutRecord, TouchRecord, DeleteRecord]


def _dump(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def encode_record(record: WALRecord) -> bytes:
    if isinstance(record, PutRecord):
        e = record.entry
        return _dump(
            {
                "op": "PUT",
                "key": e.key,
                "created_at_ms": e.created_at_ms,
                "expires_at_ms": e.expires_at_ms,
                "status": e.response.status,
                "headers": dict(e.response.headers),
                "body_b64": base64.b64encode(e.response.body).decode("ascii"),
            }
        )
    if isinstance(record, TouchRecord):
        return _dump({"op": "TOUCH", "key": record.key, "ts_ms": record.ts_ms})
    if isinstance(record, DeleteRecord):
        return _dump({"op": "DEL", "key": record.key, "ts_ms": record.ts_ms})
    raise TypeError(f"not a WAL record: {type(record).__name__}")


def decode_record(payload: bytes) -> WALRecord:
    try:
        obj = json.loads(payload.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("payload is not a JSON object")
        op = obj["op"]
        if op == "PUT":
            headers = obj["headers"]
            if not isinstance(headers, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in headers.items()
            ):
                raise ValueError("headers must map str to str")
            response = HttpResponse(
                status=_int(obj["status"]),
                headers=headers,
                body=base64.b64decode(obj["body_b64"], validate=True),
            )
            return PutRecord(
                CacheEntry(
                    key=_str(obj["key"]),
                    response=response,
                    created_at_ms=_int(obj["created_at_ms"]),
                    expires_at_ms=_int(obj["expires_at_ms"]),
                )
            )
        if op == "TOUCH":
            return TouchRecord(key=_str(obj["key"]), ts_ms=_int(obj["ts_ms"]))
        if op == "DEL":
            return DeleteRecord(key=_str(obj["key"]), ts_ms=_int(obj["ts_ms"]))
        raise ValueError(f"unknown op {op!r}")
    except (KeyError, TypeError, UnicodeDecodeError, binascii.Error, json.JSONDecodeError) as exc:
        raise ValueError(f"malformed WAL payload: {exc}") from exc


def _int(v: object) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"expected int, got {v!r}")
    return v


def _str(v: object) -> str:
    if not isinstance(v, str):
        raise ValueError(f"expected str, got {v!r}")
    return v
