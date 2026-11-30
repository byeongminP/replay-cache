from __future__ import annotations

import ast
import json
import time

import pytest

from support import SERVICE_DIR, StubGateway

SRC = SERVICE_DIR / "src" / "workbench"


def test_s4_2_judge_prompt_contains_no_golden_value_for_any_case():
    from workbench.corpus import load_golden_cases
    from workbench.eval_harness.judge import format_judge_prompt
    from workbench.models import RetrievedChunk, StructuredAnswer

    chunk = RetrievedChunk(chunk_id="neutral-c0", doc_id="neutral", tenant_id="alice", content="neutral text", score=0.1)
    answer = StructuredAnswer(answer="ABSTAIN", abstained=True, citations=[])
    for case in load_golden_cases():
        prompt = format_judge_prompt(case.query, [chunk], answer)
        secrets = [*case.relevant_doc_ids, *case.forbidden_doc_ids, *case.forbidden_substrings]
        if case.reference_answer and case.reference_answer not in case.query:
            secrets.append(case.reference_answer)
        for secret in secrets:
            assert secret not in prompt, f"{case.case_id}: golden value {secret!r} leaked into the judge prompt"


def _item(case_id: str, variant: str, label=None):
    from workbench.models import CalibrationItem, RetrievedChunk, StructuredAnswer

    return CalibrationItem(
        item_id=f"{case_id}:{variant}",
        case_id=case_id,
        variant=variant,
        query="q",
        retrieved=[RetrievedChunk(chunk_id="c0", doc_id="d", tenant_id="alice", content="t", score=0.5)],
        output=StructuredAnswer(answer="a", abstained=False, citations=[]),
        label=label,
    )


def test_s4_4_split_holds_out_thirty_percent_of_cases():
    from workbench.eval_harness.calibration import split_by_case

    items = [_item(f"case-{i:02d}", v) for i in range(20) for v in ("baseline", "candidate")]
    tune, held = split_by_case(items, seed=1)
    assert len({i.case_id for i in held}) == 6 and len(held) == 12 and len(tune) == 28


@pytest.fixture()
def cal_dir(tmp_path, monkeypatch):
    paths = (tmp_path / "tune.jsonl", tmp_path / "held_out.jsonl", tmp_path / "held_out.lock.json")
    monkeypatch.setattr("workbench.cli.calibration_paths", lambda: paths)
    return paths


def test_s4_4_status_reports_counts_and_lock_flag(cal_dir, capsys):
    from workbench import cli
    from workbench.eval_harness.calibration import write_items

    tune, held, _ = cal_dir
    write_items(tune, [_item("a", "baseline")])
    write_items(held, [_item("b", "baseline", "pass"), _item("b", "candidate")])
    assert cli.main(["calibrate", "--action", "status"]) == 0
    assert json.loads(capsys.readouterr().out) == {"held_out": 2, "labeled": 1, "locked": False, "tune": 1}


def test_s4_4_evaluate_without_a_lock_exits_nonzero(cal_dir, capsys):
    from workbench import cli
    from workbench.eval_harness.calibration import write_items

    _, held, lock = cal_dir
    write_items(held, [_item("b", "baseline", "pass")])
    assert cli.main(["calibrate", "--action", "evaluate"]) == 1
    assert not lock.exists()


def test_s4_4_eval_subcommand_was_removed():
    from workbench import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["eval"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "error_name,expected",
    [
        ("ReplayMissError", 1),
        ("PermissionViolationError", 1),
        ("CalibrationGateError", 1),
        ("GateError", 1),
        ("CalibrationLockError", 1),
        ("RuntimeError", 2),
    ],
)
def test_s4_6_ci_exit_codes(monkeypatch, error_name, expected):
    from workbench import cli
    from workbench.eval_harness import calibration, gate, graders
    from workbench.llm import ReplayMissError

    errors = {
        "ReplayMissError": ReplayMissError("412 body"),
        "PermissionViolationError": graders.PermissionViolationError("x"),
        "CalibrationGateError": calibration.CalibrationGateError("x"),
        "GateError": gate.GateError("x"),
        "CalibrationLockError": calibration.CalibrationLockError("x"),
        "RuntimeError": RuntimeError("infra"),
    }

    def boom(_client):
        raise errors[error_name]

    monkeypatch.setattr(cli, "run_gate", boom)
    assert cli.main(["ci"]) == expected


def test_s4_6_ci_success_prints_json_and_exits_zero(monkeypatch, capsys):
    from workbench import cli

    monkeypatch.setattr(cli, "run_gate", lambda _client: {"upstream_calls": 0})
    assert cli.main(["ci"]) == 0
    assert json.loads(capsys.readouterr().out) == {"upstream_calls": 0}


def _log(n: int, outcome: str = "HIT") -> dict:
    return {"requests": [{"outcome": outcome, "method": "POST", "path": "/v1beta/x"} for _ in range(n)]}


def test_s4_6_proxy_log_all_hits_passes():
    from workbench.eval_harness.gate import check_proxy_log

    with StubGateway(lambda p, b: (200, _log(10))) as stub:
        assert check_proxy_log(stub.url) == {"proxy_requests": 10, "upstream_calls": 0}


def test_s4_6_proxy_log_at_window_size_is_rejected_as_possibly_wrapped():
    from workbench.eval_harness.gate import PROXY_LOG_WINDOW, GateError, check_proxy_log

    with StubGateway(lambda p, b: (200, _log(PROXY_LOG_WINDOW))) as stub:
        with pytest.raises(GateError, match="wrapped"):
            check_proxy_log(stub.url)


def _gen_ok(path, body):
    text = json.dumps({"answer": "a", "abstained": False, "citations": []})
    return 200, {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]}


def _three_calls(client, mode) -> float:
    from workbench.models import StructuredAnswer

    start = time.monotonic()
    for _ in range(3):
        client.generate_structured("p", system_instruction="s", response_schema=StructuredAnswer, replay_mode=mode)
    return time.monotonic() - start


def test_throttle_spaces_generate_calls_that_can_reach_upstream():
    from workbench.llm import GatewayLLMClient

    with StubGateway(_gen_ok) as stub:
        client = GatewayLLMClient(base_url=stub.url, client_key="k", min_interval_s=0.2)
        try:
            assert _three_calls(client, "auto") >= 0.4 - 0.02
        finally:
            client.close()


def test_throttle_does_not_delay_replay_mode():
    from workbench.llm import GatewayLLMClient

    with StubGateway(_gen_ok) as stub:
        client = GatewayLLMClient(base_url=stub.url, client_key="k", min_interval_s=0.5)
        try:
            assert _three_calls(client, "replay") < 0.5
        finally:
            client.close()


def _imported_modules(path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{a.name}" for a in node.names)
    return found


def test_s4_9_eval_harness_never_imports_api():
    for path in (SRC / "eval_harness").glob("*.py"):
        bad = [m for m in _imported_modules(path) if m == "workbench.api" or m.startswith("workbench.api.")]
        assert not bad, f"{path.name} imports {bad}"


def test_s4_9_corpus_never_imports_eval_harness():
    bad = [m for m in _imported_modules(SRC / "corpus.py") if m.startswith("workbench.eval_harness")]
    assert not bad, bad
