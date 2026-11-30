from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from typing import Sequence

import httpx

from workbench.config import get_settings
from workbench.db import apply_migrations, check_db_health
from workbench.eval_harness.calibration import (
    CalibrationGateError,
    CalibrationLockError,
    SPLIT_SEED,
    calibration_paths,
    generate_split_files,
    lock_calibration,
    read_items,
    run_calibration_eval,
)
from workbench.eval_harness.gate import (
    RECORD_GEN_RPM,
    GateError,
    prepare_corpus,
    record_fixture,
    run_both_variants,
    run_gate,
)
from workbench.eval_harness.graders import PermissionViolationError
from workbench.eval_harness.judge import judge_response
from workbench.eval_harness.runner import build_items
from workbench.llm import GatewayLLMClient, ReplayMissError

MODES = ["auto", "refresh", "bypass", "replay"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="workbench")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("migrate", help="Apply idempotent SQL schema and RLS migrations")
    sub.add_parser("check", help="Verify database connectivity")
    seed_p = sub.add_parser("seed", help="Seed the 3-tenant corpus (idempotent); --embed fills missing embeddings")
    seed_p.add_argument("--embed", action="store_true", help="embed chunks without an embedding via the gateway")
    seed_p.add_argument("--mode", choices=MODES, default="auto")

    rec_p = sub.add_parser("record", help="Live pass: embed, run both variants and judge everything; compacts the WAL")
    rec_p.add_argument("--workers", type=int, default=4)

    sub.add_parser("ci", help="Replay-only gate: zero ACL violations, zero non-HIT requests, calibration if locked")

    cal_p = sub.add_parser("calibrate", help="Judge calibration lifecycle")
    cal_p.add_argument("--action", choices=["status", "generate", "lock", "evaluate"], default="status")
    return parser


def _seed(embed: bool, mode: str, owner_dsn: str) -> int:
    from workbench.corpus import embed_missing, load_corpus, seed_corpus
    from workbench.db import owner_connection

    with owner_connection(owner_dsn) as conn:
        report = seed_corpus(conn, load_corpus())
        conn.commit()
        print(json.dumps(dataclasses.asdict(report)))
        if embed:
            from workbench.llm import GatewayLLMClient, ReplayMissError

            client = GatewayLLMClient()
            try:
                count = embed_missing(
                    conn,
                    lambda text: client.embed_text(text, task_type="RETRIEVAL_DOCUMENT", replay_mode=mode),
                )
            except ReplayMissError as exc:
                conn.rollback()
                print(f"replay miss while embedding: {exc.detail}", file=sys.stderr)
                return 1
            finally:
                client.close()
            conn.commit()
            print(json.dumps({"embedded": count}))
    return 0


def _record(workers: int) -> int:
    client = GatewayLLMClient(min_interval_s=60.0 / RECORD_GEN_RPM)
    try:
        summary = record_fixture(client, workers=workers)
    except ReplayMissError as exc:
        print(f"replay miss while recording: {exc.detail}", file=sys.stderr)
        return 1
    finally:
        client.close()
    print(json.dumps({**summary, "compaction": _compact_replay_cache()}, sort_keys=True))
    return 0


def _compact_replay_cache() -> dict:
    settings = get_settings()
    with httpx.Client(timeout=60.0) as http:
        resp = http.post(
            f"{settings.replay_cache_url.rstrip('/')}/__replay/compact",
            headers={"authorization": f"Bearer {settings.replay_admin_token}"},
        )
    resp.raise_for_status()
    return resp.json()


def _ci() -> int:
    client = GatewayLLMClient()
    try:
        result = run_gate(client)
    except ReplayMissError as exc:
        print(f"412 replay miss, change or missing recording: {exc.detail}", file=sys.stderr)
        return 1
    except (PermissionViolationError, CalibrationGateError, CalibrationLockError, GateError) as exc:
        print(f"ci failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - infrastructure failure, distinct exit code
        print(f"ci error: {exc!r}", file=sys.stderr)
        return 2
    finally:
        client.close()
    print(json.dumps(result, sort_keys=True))
    return 0


def _calibrate(action: str) -> int:
    tune, held_out, lock = calibration_paths()

    if action == "status":
        held = read_items(held_out) if held_out.is_file() else []
        tuned = read_items(tune) if tune.is_file() else []
        status = {
            "tune": len(tuned),
            "held_out": len(held),
            "labeled": sum(1 for item in held if item.label is not None),
            "locked": lock.is_file(),
        }
        print(json.dumps(status, sort_keys=True))
        return 0

    if action == "generate":
        client = GatewayLLMClient()
        try:
            prepare_corpus(client, mode="replay")
            results = run_both_variants(client, mode="replay", workers=4)
        except ReplayMissError as exc:
            print(f"412 replay miss, record first: {exc.detail}", file=sys.stderr)
            return 1
        finally:
            client.close()
        items = build_items(results["baseline"] + results["candidate"])
        try:
            n_tune, n_held = generate_split_files(items, tune, held_out, seed=SPLIT_SEED)
        except FileExistsError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(json.dumps({"tune": n_tune, "held_out": n_held, "held_out_path": str(held_out)}, sort_keys=True))
        return 0

    if action == "lock":
        try:
            digest = lock_calibration(held_out, lock)
        except CalibrationLockError as exc:
            print(f"lock refused: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({"locked": True, "sha256": digest}, sort_keys=True))
        return 0

    client = GatewayLLMClient()
    try:
        report = run_calibration_eval(
            held_out,
            lock,
            judge=lambda item: judge_response(client, item.query, item.retrieved, item.output, replay_mode="replay"),
        )
    except (CalibrationLockError, ReplayMissError) as exc:
        print(f"evaluate refused: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()
    print(report.model_dump_json())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    settings = get_settings()

    if args.command == "migrate":
        applied = apply_migrations(settings.owner_database_url)
        print(f"applied migrations: {', '.join(applied)}")
        return 0

    if args.command == "check":
        owner_ok = check_db_health(settings.owner_database_url)
        app_ok = check_db_health(settings.app_database_url)
        if not (owner_ok and app_ok):
            print(f"db check failed: owner_ok={owner_ok} app_ok={app_ok}", file=sys.stderr)
            return 1
        print("workbench check ok")
        return 0

    if args.command == "seed":
        return _seed(args.embed, args.mode, settings.owner_database_url)

    if args.command == "record":
        return _record(args.workers)

    if args.command == "ci":
        return _ci()

    if args.command == "calibrate":
        return _calibrate(args.action)

    print(f"subcommand '{args.command}' is not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
