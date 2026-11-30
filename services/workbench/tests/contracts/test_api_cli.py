from __future__ import annotations

from support import PRECONDITION_412, StubGateway


def _fresh_settings(monkeypatch, **env: str) -> None:
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from workbench import config

    clear = getattr(config.get_settings, "cache_clear", None)
    if clear:
        clear()


def test_health_reports_live_db(db_settings):
    from fastapi.testclient import TestClient

    from workbench.api.app import create_app

    resp = TestClient(create_app()).get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "workbench"
    assert body["db_ok"] is True
    assert "status" in body and "replay_cache_url" in body


def test_rag_query_replay_miss_returns_412(db_settings, monkeypatch):
    from fastapi.testclient import TestClient

    from workbench.api.app import create_app
    from workbench.db import apply_migrations

    apply_migrations()
    with StubGateway(lambda p, b: PRECONDITION_412) as stub:
        _fresh_settings(monkeypatch, REPLAY_CACHE_URL=stub.url, REPLAY_CLIENT_KEY="eval-suite-v1")
        try:
            client = TestClient(create_app())
            resp = client.post(
                "/api/rag/query",
                json={
                    "principal": {"tenant_id": "alice", "roles": ["engineering"]},
                    "query": "quarterly revenue forecast",
                    "variant": "baseline",
                    "replay_mode": "replay",
                },
            )
        finally:
            monkeypatch.undo()
            _fresh_settings(monkeypatch)
    assert resp.status_code == 412, resp.text
    assert isinstance(resp.json(), dict)
    assert stub.requests, "412 must originate from the gateway stub, not request validation"


def test_cli_migrate_and_check(db_settings):
    from workbench import cli

    assert cli.main(["migrate"]) == 0
    assert cli.main(["check"]) == 0


def test_record_compacts_replay_cache_with_the_admin_token(monkeypatch):
    from workbench import cli

    with StubGateway(lambda p, b: (200, {"bytes_before": 9, "bytes_after": 3, "entries_written": 1})) as stub:
        _fresh_settings(monkeypatch, REPLAY_CACHE_URL=stub.url, REPLAY_ADMIN_TOKEN="s3cret")
        try:
            result = cli._compact_replay_cache()
        finally:
            monkeypatch.undo()
            _fresh_settings(monkeypatch)
    assert result == {"bytes_before": 9, "bytes_after": 3, "entries_written": 1}
    ((path, headers, _),) = stub.requests
    assert path == "/__replay/compact" and headers["authorization"] == "Bearer s3cret"


def test_record_fails_loudly_when_replay_cache_refuses_the_compaction(monkeypatch):
    import httpx
    import pytest

    from workbench import cli

    with StubGateway(lambda p, b: (401, {"error": "unauthorized"})) as stub:
        _fresh_settings(monkeypatch, REPLAY_CACHE_URL=stub.url, REPLAY_ADMIN_TOKEN="wrong")
        try:
            with pytest.raises(httpx.HTTPStatusError):
                cli._compact_replay_cache()
        finally:
            monkeypatch.undo()
            _fresh_settings(monkeypatch)
