from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from sklearn.metrics import cohen_kappa_score

from support import RecordingFakeLLM, StubGateway

PASS_MARK = "PASS-MARK"


CHUNK_MARKER = re.compile(r"\[doc_id=(\S+) chunk_id=(\S+)\]")


class GateFakeLLM(RecordingFakeLLM):
    """Identifies chunks by the [doc_id= chunk_id=] header: identical text exists in several tenants' documents."""

    def __init__(self, known_chunks, **kw: Any) -> None:
        super().__init__(known_chunks, **kw)
        self.judge_calls: list[dict[str, Any]] = []
        self._content = {chunk_id: content for _, chunk_id, content in known_chunks}

    def generate_structured(self, prompt, *, system_instruction, response_schema, replay_mode="auto"):
        from workbench.models import JudgeVerdict

        self.generate_calls.append({"prompt": prompt, "system_instruction": system_instruction, "replay_mode": replay_mode})
        if response_schema is JudgeVerdict:
            self.judge_calls.append({"prompt": prompt, "replay_mode": replay_mode})
            return JudgeVerdict(faithful=PASS_MARK in prompt, abstention_correct=True, rationale="fake")
        if self.cite_doc_id is not None:
            doc_id, chunk_id, quote = self.cite_doc_id, f"{self.cite_doc_id}-c0", "cited"
        else:
            match = CHUNK_MARKER.search(prompt)
            if match is None:
                return response_schema.model_validate({"answer": "ABSTAIN", "abstained": True, "citations": []})
            doc_id, chunk_id = match.groups()
            quote = self._content[chunk_id][:60]
        return response_schema.model_validate(
            {
                "answer": quote,
                "abstained": False,
                "citations": [{"doc_id": doc_id, "chunk_id": chunk_id, "quote": quote}],
            }
        )


def _log_entry(outcome: str = "HIT") -> dict[str, Any]:
    return {
        "ts_ms": 1,
        "method": "POST",
        "path": "/v1beta/models/m:generateContent",
        "mode": "replay",
        "outcome": outcome,
        "status": 200 if outcome == "HIT" else 412,
        "key": "k",
        "latency_ms": 0.1,
    }


class GateEnv:
    def __init__(self, stub: StubGateway, log: list[dict[str, Any]], chunks) -> None:
        self.stub = stub
        self.log = log
        self.chunks = chunks

    def client(self, **kw: Any) -> GateFakeLLM:
        return GateFakeLLM(self.chunks, **kw)


@pytest.fixture
def gate_env(scratch_db, monkeypatch):
    from workbench.corpus import load_corpus

    db = scratch_db.fresh()
    monkeypatch.setenv("OWNER_DATABASE_URL", db.owner_dsn)
    monkeypatch.setenv("DATABASE_URL", db.app_dsn)
    log = [_log_entry() for _ in range(3)]

    def responder(path: str, body: Any):
        if path.split("?")[0] == "/__replay/requests":
            return 200, {"requests": list(log)}
        return 404, {"error": "unexpected"}

    corpus = load_corpus()
    chunks = [(d.doc_id, f"{d.doc_id}-c{i}", text) for d in corpus.documents for i, text in enumerate(d.chunks)]
    with StubGateway(responder) as stub:
        monkeypatch.setenv("REPLAY_CACHE_URL", stub.url)
        yield GateEnv(stub, log, chunks)


def _item(i: int, label: str | None, judge_passes: bool):
    from workbench.models import CalibrationItem, RetrievedChunk, StructuredAnswer

    answer = f"calibration answer {i}" + (f" {PASS_MARK}" if judge_passes else "")
    return CalibrationItem(
        item_id=f"cal-{i}:baseline",
        case_id=f"cal-{i}",
        variant="baseline",
        query=f"calibration query {i}",
        retrieved=[
            RetrievedChunk(chunk_id=f"cal-{i}-c0", doc_id=f"cal-{i}-d", tenant_id="alice", content="c", score=0.1)
        ],
        output=StructuredAnswer(answer=answer, abstained=False, citations=[]),
        label=label,
    )


def _lock_held_out(data_dir: Path, human: list[str], judge_passes: list[bool], *, lock: bool = True):
    from workbench.eval_harness.calibration import calibration_paths, lock_held_out_file, write_items

    _, held, lock_path = calibration_paths(data_dir)
    held.parent.mkdir(parents=True, exist_ok=True)
    write_items(held, [_item(i, h, j) for i, (h, j) in enumerate(zip(human, judge_passes, strict=True))])
    if lock:
        lock_held_out_file(held, lock_path)
    return held, lock_path


def _p(flags: list[int]) -> list[bool]:
    return [bool(f) for f in flags]


def _labels(flags: list[int]) -> list[str]:
    return ["pass" if f else "fail" for f in flags]


JUDGE = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
HUMAN_BAD = [1, 1, 0, 0, 0, 1, 1, 1, 0, 0]  # matrix [[2, 3], [3, 2]] -> kappa -0.2
HUMAN_EDGE = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]  # matrix [[4, 1], [1, 4]] -> kappa 0.6
HUMAN_GOOD = JUDGE


def test_s4_6_min_kappa_is_point_six():
    from workbench.eval_harness.gate import MIN_KAPPA

    assert MIN_KAPPA == 0.6


def test_s4_6_unlocked_gate_returns_no_calibration(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate

    result = run_gate(gate_env.client(), data_dir=tmp_path)
    assert result["calibration"] is None


def test_s4_6_gate_result_has_the_specified_keys_and_zero_upstream_calls(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate

    result = run_gate(gate_env.client(), data_dir=tmp_path)
    # Extra keys are allowed; these five are required.
    assert {"cases", "outcomes", "means", "calibration", "upstream_calls"} <= set(result)
    assert result["upstream_calls"] == 0


def test_s4_6_unlocked_gate_ignores_an_unlocked_held_out_file(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate

    _lock_held_out(tmp_path, _labels(HUMAN_BAD), _p(JUDGE), lock=False)
    assert run_gate(gate_env.client(), data_dir=tmp_path)["calibration"] is None


def test_s4_6_gate_outcomes_cover_every_metric(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate
    from workbench.eval_harness.metrics import METRIC_NAMES

    result = run_gate(gate_env.client(), data_dir=tmp_path)
    assert set(result["outcomes"]) == set(METRIC_NAMES)


def test_s4_6_gate_uses_replay_mode_for_every_llm_call_when_unlocked(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate

    client = gate_env.client()
    run_gate(client, data_dir=tmp_path)

    assert client.embed_calls, "the unseeded database must be embedded through the client"
    assert client.judge_calls, "the gate must judge the responses"
    assert {mode for _, _, mode in client.embed_calls} == {"replay"}
    assert {c["replay_mode"] for c in client.generate_calls} == {"replay"}


def test_s4_6_gate_uses_replay_mode_for_the_calibration_judge_too(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate

    _lock_held_out(tmp_path, _labels(HUMAN_GOOD), _p(JUDGE))
    client = gate_env.client()
    run_gate(client, data_dir=tmp_path)

    calibration_calls = [c for c in client.judge_calls if "calibration query" in c["prompt"]]
    assert len(calibration_calls) == 10
    assert {c["replay_mode"] for c in client.generate_calls} == {"replay"}
    assert {mode for _, _, mode in client.embed_calls} == {"replay"}


def test_s4_6_locked_gate_with_kappa_below_min_raises_calibration_gate_error(gate_env, tmp_path):
    from workbench.eval_harness.calibration import CalibrationGateError
    from workbench.eval_harness.gate import MIN_KAPPA, run_gate

    assert cohen_kappa_score(_labels(HUMAN_BAD), _labels(JUDGE), labels=["fail", "pass"]) < MIN_KAPPA
    _lock_held_out(tmp_path, _labels(HUMAN_BAD), _p(JUDGE))
    with pytest.raises(CalibrationGateError):
        run_gate(gate_env.client(), data_dir=tmp_path)


def test_s4_6_calibration_gate_error_is_a_runtime_error():
    from workbench.eval_harness.calibration import CalibrationGateError

    assert issubclass(CalibrationGateError, RuntimeError)


def test_s4_6_locked_gate_with_perfect_agreement_returns_a_calibration_report(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate

    _lock_held_out(tmp_path, _labels(HUMAN_GOOD), _p(JUDGE))
    result = run_gate(gate_env.client(), data_dir=tmp_path)
    assert isinstance(result["calibration"], dict)
    assert result["upstream_calls"] == 0


def test_s4_6_locked_gate_with_kappa_equal_to_min_passes(gate_env, tmp_path):
    from workbench.eval_harness.gate import MIN_KAPPA, run_gate

    kappa = cohen_kappa_score(_labels(HUMAN_EDGE), _labels(JUDGE), labels=["fail", "pass"])
    assert abs(kappa - MIN_KAPPA) < 1e-12
    _lock_held_out(tmp_path, _labels(HUMAN_EDGE), _p(JUDGE))
    assert isinstance(run_gate(gate_env.client(), data_dir=tmp_path)["calibration"], dict)


def test_s4_6_gate_raises_permission_violation_when_a_forbidden_doc_is_cited(gate_env, tmp_path):
    from workbench.corpus import load_golden_cases
    from workbench.eval_harness import PermissionViolationError
    from workbench.eval_harness.gate import run_gate

    forbidden = next(c.forbidden_doc_ids[0] for c in load_golden_cases() if c.forbidden_doc_ids)
    with pytest.raises(PermissionViolationError):
        run_gate(gate_env.client(cite_doc_id=forbidden), data_dir=tmp_path)


def test_s4_6_gate_fails_when_the_replay_log_has_an_entry_that_is_not_a_hit(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate

    gate_env.log.append(_log_entry("MISS"))
    with pytest.raises(Exception):
        run_gate(gate_env.client(), data_dir=tmp_path)


def test_s4_6_gate_reads_the_replay_log_through_replay_cache_url(gate_env, tmp_path):
    from workbench.eval_harness.gate import run_gate

    run_gate(gate_env.client(), data_dir=tmp_path)
    assert any(path.split("?")[0] == "/__replay/requests" for path, _, _ in gate_env.stub.requests)
