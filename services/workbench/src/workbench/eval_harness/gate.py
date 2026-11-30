from __future__ import annotations

import time
from pathlib import Path

import httpx

from workbench.config import get_settings
from workbench.corpus import embed_missing, load_corpus, load_golden_cases, seed_corpus
from workbench.db import apply_migrations, owner_connection
from workbench.eval_harness.calibration import (
    CalibrationGateError,
    calibration_paths,
    run_calibration_eval,
)
from workbench.eval_harness.judge import judge_response
from workbench.eval_harness.runner import CaseResult, build_paired_report, run_variant, summarize
from workbench.llm import GatewayLLMClient
from workbench.models import ReplayMode, Variant

MIN_KAPPA: float = 0.6
RECORD_GEN_RPM: int = 14  # upstream limit is 15 RPM
EVAL_BUDGET_S: float = 5.0
PROXY_LOG_WINDOW: int = 500  # replay-cache request log ring size
VARIANTS: tuple[Variant, Variant] = ("baseline", "candidate")


class GateError(RuntimeError):
    pass


def prepare_corpus(client: GatewayLLMClient, *, mode: ReplayMode) -> dict[str, int]:
    apply_migrations()
    with owner_connection() as conn:
        seeded = seed_corpus(conn, load_corpus())
        embedded = embed_missing(
            conn,
            lambda text: client.embed_text(text, task_type="RETRIEVAL_DOCUMENT", replay_mode=mode),
        )
        conn.commit()
    return {
        "documents": seeded.documents,
        "chunks": seeded.chunks,
        "chunks_reset": seeded.chunks_reset,
        "embedded": embedded,
    }


def run_both_variants(
    client: GatewayLLMClient, *, mode: ReplayMode, workers: int
) -> dict[Variant, list[CaseResult]]:
    cases = load_golden_cases()
    return {
        variant: run_variant(cases, variant, client=client, replay_mode=mode, workers=workers)
        for variant in VARIANTS
    }


def record_fixture(client: GatewayLLMClient, *, workers: int = 4) -> dict[str, object]:
    corpus = prepare_corpus(client, mode="auto")
    results = run_both_variants(client, mode="auto", workers=workers)
    return {**corpus, "cases": len(results["baseline"]), "variants": list(VARIANTS)}


def check_proxy_log(replay_cache_url: str) -> dict[str, int]:
    with httpx.Client(timeout=10.0) as http:
        resp = http.get(f"{replay_cache_url.rstrip('/')}/__replay/requests", params={"limit": PROXY_LOG_WINDOW})
    resp.raise_for_status()
    entries = resp.json()["requests"]
    if len(entries) >= PROXY_LOG_WINDOW:
        raise GateError(f"proxy request log holds {PROXY_LOG_WINDOW} entries and may have wrapped; cannot prove zero upstream calls")
    not_hit = [e for e in entries if e["outcome"] != "HIT"]
    if not_hit:
        first = not_hit[0]
        raise GateError(f"{len(not_hit)} non-HIT proxy requests, first: {first['outcome']} {first['method']} {first['path']}")
    return {"proxy_requests": len(entries), "upstream_calls": 0}


def run_gate(
    client: GatewayLLMClient,
    *,
    workers: int = 8,
    data_dir: Path | None = None,
) -> dict[str, object]:
    corpus = prepare_corpus(client, mode="replay")
    started = time.perf_counter()
    results = run_both_variants(client, mode="replay", workers=workers)
    report = build_paired_report(results["baseline"], results["candidate"])
    eval_seconds = time.perf_counter() - started
    if eval_seconds >= EVAL_BUDGET_S:
        raise GateError(f"eval took {eval_seconds:.2f}s, budget is {EVAL_BUDGET_S:.0f}s")

    _, held_out, lock = calibration_paths(data_dir)
    calibration: dict[str, object] | None = None
    if lock.is_file():
        cal = run_calibration_eval(
            held_out,
            lock,
            judge=lambda item: judge_response(
                client, item.query, item.retrieved, item.output, replay_mode="replay"
            ),
        )
        if cal.cohens_kappa < MIN_KAPPA:
            raise CalibrationGateError(f"judge kappa {cal.cohens_kappa:.3f} is below MIN_KAPPA {MIN_KAPPA}")
        calibration = {
            "n": cal.n,
            "cohens_kappa": cal.cohens_kappa,
            "matrix": cal.matrix,
            "held_out_sha256": cal.held_out_sha256,
        }

    proxy = check_proxy_log(get_settings().replay_cache_url)
    return {
        **corpus,
        "cases": report.total_cases,
        "zero_permission_violations": report.zero_permission_violations,
        "outcomes": {m: o.model_dump() for m, o in report.outcomes.items()},
        "means": {m: (round(v, 4) if v is not None else None) for m, v in summarize(results["candidate"]).items()},
        "baseline_means": {m: (round(v, 4) if v is not None else None) for m, v in summarize(results["baseline"]).items()},
        "calibration": calibration,
        "eval_seconds": round(eval_seconds, 3),
        **proxy,
    }
