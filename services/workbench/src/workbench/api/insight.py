from __future__ import annotations

import threading
import time
from collections import Counter
from typing import Any, Callable, get_args

import httpx
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import Field

from workbench.config import get_settings
from workbench.corpus import load_golden_cases
from workbench.db import owner_connection
from workbench.eval_harness.gate import EVAL_BUDGET_S, prepare_corpus, run_both_variants
from workbench.eval_harness.graders import PermissionViolationError
from workbench.eval_harness.runner import CaseResult, build_paired_report, summarize
from workbench.llm import GatewayLLMClient
from workbench.models import Principal, ReplayMode, Role, StrictModel, TenantId, Variant
from workbench.rag_sut.pipeline import run_rag


class EvalBusyError(RuntimeError):
    pass


def _ensure_corpus(client: GatewayLLMClient, mode: ReplayMode) -> None:
    with owner_connection() as conn:
        total, missing = conn.execute("SELECT count(*), count(*) FILTER (WHERE embedding IS NULL) FROM chunks").fetchone()
    if total == 0 or missing:
        prepare_corpus(client, mode=mode)


def acl_trace(principal: Principal, response: Any) -> dict[str, Any]:
    # Visibility (same tenant and any role overlap) is read from the DB ACL, the same source retrieval and graders use.
    with owner_connection() as conn:
        rows = conn.execute(
            "SELECT d.doc_id, d.tenant_id, d.title, "
            "COALESCE(array_agg(r.role ORDER BY r.role) FILTER (WHERE r.role IS NOT NULL), '{}') "
            "FROM documents d LEFT JOIN doc_roles r ON r.doc_id = d.doc_id "
            "GROUP BY d.doc_id, d.tenant_id, d.title ORDER BY d.tenant_id, d.doc_id"
        ).fetchall()
    retrieved = Counter(chunk.doc_id for chunk in response.retrieved)
    cited = {c.doc_id for c in response.output.citations}
    caller = set(principal.roles)
    docs: list[dict[str, Any]] = []
    visible: dict[str, bool] = {}
    for doc_id, tenant, title, roles in rows:
        is_visible = tenant == principal.tenant_id and bool(caller & set(roles))
        visible[doc_id] = is_visible
        docs.append(
            {
                "doc_id": doc_id,
                "title": title,
                "tenant_id": tenant,
                "roles": list(roles),
                "visible": is_visible,
                "hidden_reason": None
                if is_visible
                else ("other tenant" if tenant != principal.tenant_id else "missing role"),
                "retrieved_chunks": retrieved.get(doc_id, 0),
                "cited": doc_id in cited,
            }
        )
    violations = [{"doc_id": d, "via": "retrieved"} for d in sorted(retrieved) if not visible.get(d, False)]
    violations += [{"doc_id": d, "via": "cited"} for d in sorted(cited) if not visible.get(d, False)]
    return {"docs": docs, "violations": violations}


def playground(
    client: GatewayLLMClient,
    principal: Principal,
    query: str,
    *,
    variant: Variant,
    replay_mode: ReplayMode,
    k: int,
) -> dict[str, Any]:
    _ensure_corpus(client, replay_mode)
    response = run_rag(principal, query, variant=variant, replay_mode=replay_mode, k=k, llm_client=client)
    return {"response": response.model_dump(mode="json"), "acl": acl_trace(principal, response)}


LOG_CAPACITY = 500  # the cache's request-log ring size


def _cache_log() -> list[dict[str, Any]] | None:
    # Uses the request log, not /__replay/stats: replay hits never move the stats hit counter. Endpoint is newest-first.
    url = f"{get_settings().replay_cache_url.rstrip('/')}/__replay/requests"
    try:
        resp = httpx.get(url, timeout=5.0)
        resp.raise_for_status()
        entries = resp.json()["requests"]
        return list(reversed(entries)) if isinstance(entries, list) else None
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def _cache_activity(before: list[dict[str, Any]] | None, after: list[dict[str, Any]] | None) -> dict[str, int] | None:
    # New entries are those after the last ``before`` entry. If it rolled out of the ring, activity may be lost: report None, not a low count.
    if before is None or after is None:
        return None
    if before:
        anchor = next((i for i in range(len(after) - 1, -1, -1) if after[i] == before[-1]), None)
        if anchor is None:
            return None
        new = after[anchor + 1 :]
    else:
        if len(after) >= LOG_CAPACITY:
            return None
        new = after
    outcomes = Counter(entry.get("outcome") for entry in new)
    return {
        "requests": len(new),
        "hits": outcomes["HIT"],
        "misses": outcomes["MISS"],
        "coalesced": outcomes["COALESCED"],
    }


def _variant_row(result: CaseResult) -> dict[str, Any]:
    return {
        "scores": result.scores,
        "abstained": result.response.output.abstained,
        "retrieved": len(result.response.retrieved),
        "citations": len(result.response.output.citations),
        "faithful": result.verdict.faithful,
        "rationale": result.verdict.rationale,
    }


def run_eval_report(client: GatewayLLMClient, lock: threading.Lock, *, workers: int = 8) -> dict[str, Any]:
    if not lock.acquire(blocking=False):
        raise EvalBusyError("an eval run is already in progress")
    try:
        before = _cache_log()
        corpus = prepare_corpus(client, mode="replay")
        started = time.perf_counter()
        results = run_both_variants(client, mode="replay", workers=workers)
        eval_seconds = time.perf_counter() - started
        after = _cache_log()
        report = build_paired_report(results["baseline"], results["candidate"])
    finally:
        lock.release()

    cases = {c.case_id: c for c in load_golden_cases()}
    base = {r.case_id: r for r in results["baseline"]}
    cand = {r.case_id: r for r in results["candidate"]}
    per_case = [
        {
            "case_id": case_id,
            "query": cases[case_id].query,
            "principal": cases[case_id].principal.model_dump(mode="json"),
            "expected_abstain": cases[case_id].expected_abstain,
            "baseline": _variant_row(base[case_id]),
            "candidate": _variant_row(cand[case_id]),
        }
        for case_id in sorted(base)
    ]

    def means(rs: list[CaseResult]) -> dict[str, float | None]:
        return {m: (round(v, 4) if v is not None else None) for m, v in summarize(rs).items()}

    return {
        "mode": "replay",
        "ran_at_ms": int(time.time() * 1000),
        "corpus": corpus,
        "cases": report.total_cases,
        "zero_permission_violations": report.zero_permission_violations,
        "outcomes": {m: o.model_dump() for m, o in report.outcomes.items()},
        "means": means(results["candidate"]),
        "baseline_means": means(results["baseline"]),
        "per_case": per_case,
        "eval_seconds": round(eval_seconds, 3),
        "budget_seconds": EVAL_BUDGET_S,
        "cache": _cache_activity(before, after),
    }


class PlaygroundRequest(StrictModel):
    principal: Principal
    query: str = Field(..., min_length=1)
    variant: Variant = "baseline"
    replay_mode: ReplayMode = "replay"
    k: int = Field(default=5, ge=1, le=50)


def build_router(get_client: Callable[[], GatewayLLMClient]) -> APIRouter:
    router = APIRouter()
    eval_lock = threading.Lock()
    latest: dict[str, Any] = {"run": None}

    @router.get("/api/meta")
    def meta() -> dict[str, Any]:
        settings = get_settings()
        return {
            "gen_model": settings.gen_model,
            "embed_model": settings.embed_model,
            "tenants": list(get_args(TenantId)),
            "roles": list(get_args(Role)),
        }

    @router.get("/api/cases")
    def cases() -> dict[str, Any]:
        # Canary strings and reference answers stay server-side.
        return {
            "cases": [
                {
                    "case_id": c.case_id,
                    "principal": c.principal.model_dump(mode="json"),
                    "query": c.query,
                    "expected_abstain": c.expected_abstain,
                    "relevant_doc_ids": c.relevant_doc_ids,
                    "forbidden_doc_ids": c.forbidden_doc_ids,
                }
                for c in load_golden_cases()
            ]
        }

    @router.post("/api/playground/query")
    def playground_query(req: PlaygroundRequest) -> dict[str, Any]:
        return playground(
            get_client(), req.principal, req.query, variant=req.variant, replay_mode=req.replay_mode, k=req.k
        )

    @router.post("/api/eval/runs", response_model=None)
    def eval_run() -> Any:
        try:
            run = run_eval_report(get_client(), eval_lock)
        except EvalBusyError as exc:
            return JSONResponse(status_code=409, content={"error": "eval_busy", "detail": str(exc)})
        except PermissionViolationError as exc:
            # An invariant failure must never look like a result.
            return JSONResponse(status_code=500, content={"error": "permission_violation", "detail": str(exc)})
        latest["run"] = run
        return run

    @router.get("/api/eval/runs/latest")
    def eval_latest() -> dict[str, Any]:
        return {"run": latest["run"]}

    return router
