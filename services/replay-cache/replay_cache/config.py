from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class Config:
    host: str = "0.0.0.0"
    port: int = 8787
    wal_path: str = "/data/replay.wal"
    capacity: int = 1024
    default_ttl_s: int = 3600
    upstream_base: str = "https://generativelanguage.googleapis.com"
    upstream_api_key: str | None = None
    allow_crash: bool = False
    admin_token: str | None = field(default=None, repr=False)  # bearer token for every non-GET /__replay/ route; unset disables them
    fixture_path: str | None = None  # read-only WAL that POST /__replay/fixture loads
    request_log_size: int = 500
    upstream_timeout_s: float = 60.0


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def load_config(env: Mapping[str, str] | None = None) -> Config:
    env = os.environ if env is None else env
    d = Config()
    return Config(
        host=env.get("REPLAY_HOST") or d.host,
        port=_int(env, "REPLAY_PORT", d.port),
        wal_path=env.get("REPLAY_WAL_PATH") or d.wal_path,
        capacity=_int(env, "REPLAY_CAPACITY", d.capacity),
        upstream_base=env.get("REPLAY_UPSTREAM_BASE") or d.upstream_base,
        default_ttl_s=_int(env, "REPLAY_DEFAULT_TTL_S", d.default_ttl_s),
        upstream_api_key=env.get("GEMINI_API_KEY") or None,
        allow_crash=env.get("REPLAY_ALLOW_CRASH", "") == "1",
        admin_token=env.get("REPLAY_ADMIN_TOKEN") or None,
        fixture_path=env.get("REPLAY_FIXTURE_PATH") or None,
    )
