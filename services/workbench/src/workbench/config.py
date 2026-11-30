from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    owner_database_url: str = "postgresql://postgres:postgres@postgres:5432/workbench"
    app_database_url: str = "postgresql://workbench_app:workbench_app_pw@postgres:5432/workbench"
    replay_cache_url: str = "http://replay-cache:8787"
    replay_client_key: str = "eval-suite-v1"
    replay_admin_token: str = field(default="", repr=False)  # bearer token for replay-cache's state-changing control routes
    gen_model: str = "gemini-3.5-flash-lite"
    embed_model: str = "gemini-embedding-001"


def get_settings() -> Settings:
    return Settings(
        owner_database_url=os.environ.get(
            "OWNER_DATABASE_URL",
            Settings.owner_database_url,
        ),
        app_database_url=os.environ.get(
            "DATABASE_URL",
            Settings.app_database_url,
        ),
        replay_cache_url=os.environ.get("REPLAY_CACHE_URL", Settings.replay_cache_url),
        replay_client_key=os.environ.get("REPLAY_CLIENT_KEY", Settings.replay_client_key),
        replay_admin_token=os.environ.get("REPLAY_ADMIN_TOKEN", Settings.replay_admin_token),
        gen_model=os.environ.get("GEN_MODEL", Settings.gen_model),
        embed_model=os.environ.get("EMBED_MODEL", Settings.embed_model),
    )


get_settings.cache_clear = lambda: None  # type: ignore[attr-defined]
