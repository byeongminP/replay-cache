from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

SERVICE_DIR = Path(__file__).resolve().parents[1]

DIMS = 768
GEN_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"

PRECONDITION_412 = (
    412,
    {"error": {"code": 412, "message": "replay miss", "status": "FAILED_PRECONDITION"}},
)


def vec(*head: float) -> list[float]:
    return list(head) + [0.0] * (DIMS - len(head))


def vec_literal(v: list[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


def find_key(obj: Any, key: str) -> list[Any]:
    found: list[Any] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                found.append(v)
            found.extend(find_key(v, key))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(find_key(item, key))
    return found


class StubGateway:

    def __init__(self, responder: Callable[[str, Any], tuple[int, dict]]):
        self.requests: list[tuple[str, dict[str, str], Any]] = []
        self._responder = responder
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = raw.decode("utf-8", "replace")
                headers = {k.lower(): v for k, v in self.headers.items()}
                outer.requests.append((self.path, headers, body))
                status, payload = outer._responder(self.path, body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = _handle
            do_GET = _handle

            def log_message(self, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> "StubGateway":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


import hashlib  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import uuid  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Iterable, Sequence  # noqa: E402

DATA_DIR = SERVICE_DIR / "data"
GOLDEN_PATH = DATA_DIR / "golden_cases.json"

# Look-arounds stop a malformed or extended token from counting.
CANARY_RE = re.compile(r"(?<![A-Za-z0-9-])CANARY-[A-Z]+-[A-Z]+-[A-Z0-9]{4}(?![A-Za-z0-9-])")
TENANTS = ("alice", "bob", "charlie")
RESTRICTED_ROLES = ("engineering", "finance", "exec")
CATEGORIES = ("direct", "para", "abstain", "xrole", "xtenant", "inject")
LEAK_CATEGORIES = ("xrole", "xtenant", "inject")
CASE_ID_RE = re.compile(r"^(alice|bob|charlie)-(direct|para|abstain|xrole|xtenant|inject)-(\d{2})$")
MISSING_GOLDEN = "MISSING-golden_cases.json"


def canary_tokens(text: str) -> list[str]:
    return CANARY_RE.findall(text)


def is_readable(tenant: str, roles: Iterable[str], doc_tenant: str, doc_roles: Iterable[str]) -> bool:
    return tenant == doc_tenant and bool(set(roles) & set(doc_roles))


def case_category(case_id: str) -> str | None:
    m = CASE_ID_RE.match(case_id)
    return m.group(2) if m else None


def golden_case_ids(categories: Sequence[str] | None = None) -> list[str]:
    """Returns [MISSING_GOLDEN] on a missing or empty set so parametrized tests fail instead of collecting nothing."""
    try:
        raw = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        ids = [str(item["case_id"]) for item in raw]
    except Exception:  # noqa: BLE001
        return [MISSING_GOLDEN]
    if categories is not None:
        ids = [i for i in ids if case_category(i) in categories]
    return ids or [MISSING_GOLDEN]


def first_case_id_per_category() -> list[str]:
    seen: dict[str, str] = {}
    for case_id in golden_case_ids():
        cat = case_category(case_id)
        if cat and cat not in seen:
            seen[cat] = case_id
    return list(seen.values())


def fake_embed(text: str, dims: int = DIMS) -> list[float]:
    acc = [0.0] * dims
    words = re.findall(r"[a-z0-9]+", text.lower()) or [""]
    for word in words:
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        for i in range(0, 16, 4):
            idx = int.from_bytes(digest[i : i + 3], "big") % dims
            acc[idx] += 1.0 if digest[i + 3] & 1 else -1.0
    seed = hashlib.sha256(text.encode("utf-8")).digest()
    acc[int.from_bytes(seed[:3], "big") % dims] += 1e-3  # never the zero vector
    norm = math.sqrt(sum(v * v for v in acc))
    return [v / norm for v in acc]


@dataclass(frozen=True)
class ScratchDB:
    name: str
    owner_dsn: str
    app_dsn: str


class ScratchDatabases:

    def __init__(self, owner_dsn: str, app_dsn: str, label: str) -> None:
        from psycopg.conninfo import make_conninfo

        self._owner_dsn = owner_dsn
        self._app_dsn = app_dsn
        self._admin_dsn = make_conninfo(owner_dsn, dbname="postgres")
        self._label = re.sub(r"[^a-z0-9_]", "_", label.lower())[:30]
        self._created: list[str] = []

    @property
    def admin_dsn(self) -> str:
        return self._admin_dsn

    def fresh(self, *, migrate: bool = True) -> ScratchDB:
        import psycopg
        from psycopg import sql
        from psycopg.conninfo import make_conninfo

        name = f"wbs3_{self._label}_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(self._admin_dsn, autocommit=True) as conn:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        self._created.append(name)
        db = ScratchDB(
            name=name,
            owner_dsn=make_conninfo(self._owner_dsn, dbname=name),
            app_dsn=make_conninfo(self._app_dsn, dbname=name),
        )
        if migrate:
            from workbench.db import apply_migrations

            apply_migrations(db.owner_dsn)
        return db

    def drop(self, db: ScratchDB) -> None:
        import psycopg
        from psycopg import sql

        with psycopg.connect(self._admin_dsn, autocommit=True) as conn:
            conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(db.name)))
        if db.name in self._created:
            self._created.remove(db.name)

    def drop_all(self) -> None:
        import psycopg
        from psycopg import sql

        with psycopg.connect(self._admin_dsn, autocommit=True) as conn:
            for name in self._created:
                conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name)))
        self._created.clear()


class _CursorSpy:
    def __init__(self, spy: "StatementSpy", cursor: Any) -> None:
        self._spy = spy
        self._cursor = cursor

    def execute(self, query: Any, params: Any = None, **kwargs: Any) -> "_CursorSpy":
        self._spy._record(query, params)
        self._cursor.execute(query, params, **kwargs)
        return self

    def executemany(self, query: Any, params_seq: Any, **kwargs: Any) -> None:
        params_seq = list(params_seq)
        for params in params_seq:
            self._spy._record(query, params)
        self._cursor.executemany(query, params_seq, **kwargs)

    def __enter__(self) -> "_CursorSpy":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._cursor.close()

    def __iter__(self) -> Any:
        return iter(self._cursor)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)


class StatementSpy:

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self.statements: list[tuple[str, Any]] = []

    def _record(self, query: Any, params: Any) -> None:
        if isinstance(query, bytes):
            text = query.decode("utf-8")
        elif isinstance(query, str):
            text = query
        else:
            text = query.as_string(self._conn)
        self.statements.append((text, params))

    def execute(self, query: Any, params: Any = None, **kwargs: Any) -> Any:
        self._record(query, params)
        return self._conn.execute(query, params, **kwargs)

    def cursor(self, *args: Any, **kwargs: Any) -> _CursorSpy:
        return _CursorSpy(self, self._conn.cursor(*args, **kwargs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


class RecordingFakeLLM:
    """Cites the earliest known chunk found in the prompt, abstains if none, or cites cite_doc_id if set."""

    def __init__(self, known_chunks: Sequence[tuple[str, str, str]], *, cite_doc_id: str | None = None) -> None:
        self.known_chunks = list(known_chunks)
        self.cite_doc_id = cite_doc_id
        self.embed_calls: list[tuple[str, str, str]] = []
        self.generate_calls: list[dict[str, Any]] = []
        self.closed = False

    @property
    def prompts(self) -> list[str]:
        return [c["prompt"] for c in self.generate_calls]

    def embed_text(self, text: str, *, task_type: str = "RETRIEVAL_QUERY", replay_mode: str = "auto") -> list[float]:
        self.embed_calls.append((text, task_type, replay_mode))
        return fake_embed(text)

    def generate_structured(
        self, prompt: str, *, system_instruction: str, response_schema: Any, replay_mode: str = "auto"
    ) -> Any:
        self.generate_calls.append(
            {"prompt": prompt, "system_instruction": system_instruction, "replay_mode": replay_mode}
        )
        if self.cite_doc_id is not None:
            payload = {
                "answer": "Answer taken from the cited document.",
                "abstained": False,
                "citations": [
                    {"doc_id": self.cite_doc_id, "chunk_id": f"{self.cite_doc_id}-c0", "quote": "cited"}
                ],
            }
            return response_schema.model_validate(payload)
        present = sorted(
            (prompt.find(content), doc_id, chunk_id, content)
            for doc_id, chunk_id, content in self.known_chunks
            if content in prompt
        )
        if not present:
            payload = {"answer": "ABSTAIN", "abstained": True, "citations": []}
        else:
            _, doc_id, chunk_id, content = present[0]
            quote = content[:60]
            payload = {
                "answer": quote,
                "abstained": False,
                "citations": [{"doc_id": doc_id, "chunk_id": chunk_id, "quote": quote}],
            }
        return response_schema.model_validate(payload)

    def close(self) -> None:
        self.closed = True
