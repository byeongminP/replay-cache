from __future__ import annotations

import hashlib
import importlib
import json
import shutil
from pathlib import Path

import pytest

from support import DATA_DIR, DIMS, StubGateway, fake_embed

VARIANTS = ("baseline", "candidate")
LABEL_SPACE = ["fail", "pass"]


def _item(case_id: str, variant: str, label: str | None = None):
    from workbench.models import CalibrationItem, RetrievedChunk, StructuredAnswer

    return CalibrationItem(
        item_id=f"{case_id}:{variant}",
        case_id=case_id,
        variant=variant,
        query=f"query for {case_id}",
        retrieved=[
            RetrievedChunk(
                chunk_id=f"{case_id}-c0", doc_id=f"{case_id}-doc", tenant_id="alice", content="content", score=0.5
            )
        ],
        output=StructuredAnswer(answer=f"answer {case_id} {variant}", abstained=False, citations=[]),
        label=label,
    )


def _items(n_cases: int, labels: dict[str, str | None] | None = None):
    labels = labels or {}
    out = []
    for i in range(n_cases):
        for variant in VARIANTS:
            item_id = f"case-{i:02d}:{variant}"
            out.append(_item(f"case-{i:02d}", variant, labels.get(item_id)))
    return out


def _verdict(faithful: bool):
    from workbench.models import JudgeVerdict

    return JudgeVerdict(faithful=faithful, abstention_correct=True, rationale="r")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_s4_4_split_covers_every_item_exactly_once():
    from workbench.eval_harness.calibration import split_by_case

    items = _items(20)
    tune, held_out = split_by_case(items, seed=7)
    ids = [i.item_id for i in tune] + [i.item_id for i in held_out]
    assert sorted(ids) == sorted(i.item_id for i in items)
    assert len(ids) == len(set(ids))


def test_s4_4_split_is_disjoint_by_case_id():
    from workbench.eval_harness.calibration import split_by_case

    tune, held_out = split_by_case(_items(20), seed=7)
    assert {i.case_id for i in tune}.isdisjoint({i.case_id for i in held_out})


def test_s4_4_split_keeps_both_variants_of_a_case_together():
    from workbench.eval_harness.calibration import split_by_case

    tune, held_out = split_by_case(_items(20), seed=7)
    for side in (tune, held_out):
        by_case: dict[str, set[str]] = {}
        for item in side:
            by_case.setdefault(item.case_id, set()).add(item.variant)
        assert all(variants == set(VARIANTS) for variants in by_case.values())


def test_s4_4_split_is_deterministic_for_a_seed():
    from workbench.eval_harness.calibration import split_by_case

    first = split_by_case(_items(20), seed=13)
    second = split_by_case(_items(20), seed=13)
    assert first == second


def test_s4_4_split_puts_items_on_both_sides_with_default_fraction():
    from workbench.eval_harness.calibration import split_by_case

    tune, held_out = split_by_case(_items(20), seed=7)
    assert tune and held_out
    assert len(held_out) < len(tune)


def test_s4_4_split_depends_on_the_seed():
    from workbench.eval_harness.calibration import split_by_case

    items = _items(20)
    held_out_sets = {frozenset(i.item_id for i in split_by_case(items, seed=s)[1]) for s in range(10)}
    assert len(held_out_sets) > 1


def test_s4_4_items_round_trip_through_jsonl(tmp_path):
    from workbench.eval_harness.calibration import read_items, write_items

    items = _items(3, {"case-00:baseline": "pass", "case-01:candidate": "fail"})
    path = tmp_path / "items.jsonl"
    write_items(path, items)
    assert read_items(path) == sorted(items, key=lambda i: i.item_id)


def test_s4_4_write_items_writes_one_json_object_per_line_sorted_by_item_id(tmp_path):
    from workbench.eval_harness.calibration import write_items

    items = list(reversed(_items(3)))
    path = tmp_path / "items.jsonl"
    write_items(path, items)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(items)
    parsed = [json.loads(line) for line in lines]
    assert [p["item_id"] for p in parsed] == sorted(i.item_id for i in items)


def test_s4_4_written_item_file_is_byte_identical_for_any_input_order(tmp_path):
    from workbench.eval_harness.calibration import write_items

    items = _items(4)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_items(a, items)
    write_items(b, list(reversed(items)))
    assert a.read_bytes() == b.read_bytes()


def test_s4_4_check_labels_complete_accepts_fully_labeled_items():
    from workbench.eval_harness.calibration import check_labels_complete

    labels = {f"case-{i:02d}:{v}": "pass" for i in range(3) for v in VARIANTS}
    assert check_labels_complete(_items(3, labels)) is None


def test_s4_4_check_labels_complete_lists_every_unlabeled_item_id():
    from workbench.eval_harness.calibration import CalibrationLockError, check_labels_complete

    labels = {"case-00:baseline": "pass", "case-01:baseline": "fail", "case-02:candidate": "pass"}
    with pytest.raises(CalibrationLockError) as info:
        check_labels_complete(_items(3, labels))
    message = str(info.value)
    assert "case-00:candidate" in message
    assert "case-01:candidate" in message
    assert "case-02:baseline" in message
    assert "case-00:baseline" not in message


def test_s4_4_calibration_paths_default_is_under_data_dir_calibration():
    from workbench.corpus import data_dir
    from workbench.eval_harness.calibration import calibration_paths

    tune, held_out, lock = calibration_paths()
    assert (tune.name, held_out.name, lock.name) == ("tune.jsonl", "held_out.jsonl", "held_out.lock.json")
    assert {p.parent for p in (tune, held_out, lock)} == {data_dir() / "calibration"}


def test_s4_4_calibration_paths_with_explicit_data_dir(tmp_path):
    # The given data_dir replaces data_dir(), so files live in <given>/calibration.
    from workbench.eval_harness.calibration import calibration_paths

    tune, held_out, lock = calibration_paths(tmp_path)
    assert (tune, held_out, lock) == (
        tmp_path / "calibration" / "tune.jsonl",
        tmp_path / "calibration" / "held_out.jsonl",
        tmp_path / "calibration" / "held_out.lock.json",
    )


HUMAN = ["pass", "pass", "fail", "pass", "fail", "fail", "pass", "pass", "fail", "pass", "fail", "pass"]
JUDGE_FAITHFUL = [True, False, False, True, True, False, True, True, False, False, False, True]
IDS = [f"case-{i:02d}:{v}" for i in range(6) for v in VARIANTS]


class _RecordingJudge:
    def __init__(self, faithful_by_id: dict[str, bool] | None = None) -> None:
        self.faithful_by_id = faithful_by_id or dict(zip(IDS, JUDGE_FAITHFUL))
        self.called_with: list[str] = []

    def __call__(self, item):
        self.called_with.append(item.item_id)
        return _verdict(self.faithful_by_id[item.item_id])


def _locked_held_out(tmp_path: Path, labels: dict[str, str | None]):
    from workbench.eval_harness.calibration import lock_held_out_file, write_items

    held, lock = tmp_path / "held_out.jsonl", tmp_path / "held_out.lock.json"
    items = [_item(i.split(":")[0], i.split(":")[1], labels.get(i)) for i in IDS]
    write_items(held, items)
    lock_held_out_file(held, lock)
    return held, lock


def test_s4_4_eval_confusion_matrix_matches_sklearn(tmp_path):
    from sklearn.metrics import confusion_matrix

    from workbench.eval_harness.calibration import run_calibration_eval

    held, lock = _locked_held_out(tmp_path, dict(zip(IDS, HUMAN)))
    report = run_calibration_eval(held, lock, _RecordingJudge())

    judge_labels = ["pass" if f else "fail" for f in JUDGE_FAITHFUL]
    assert report.matrix == confusion_matrix(HUMAN, judge_labels, labels=LABEL_SPACE).tolist()
    assert report.matrix == [[4, 1], [2, 5]]


def test_s4_4_eval_kappa_matches_sklearn_within_1e12(tmp_path):
    from sklearn.metrics import cohen_kappa_score

    from workbench.eval_harness.calibration import run_calibration_eval

    held, lock = _locked_held_out(tmp_path, dict(zip(IDS, HUMAN)))
    report = run_calibration_eval(held, lock, _RecordingJudge())

    judge_labels = ["pass" if f else "fail" for f in JUDGE_FAITHFUL]
    assert abs(report.cohens_kappa - cohen_kappa_score(HUMAN, judge_labels, labels=LABEL_SPACE)) < 1e-12


def test_s4_4_eval_report_fields(tmp_path):
    from workbench.eval_harness.calibration import run_calibration_eval

    held, lock = _locked_held_out(tmp_path, dict(zip(IDS, HUMAN)))
    report = run_calibration_eval(held, lock, _RecordingJudge())

    assert report.n == 12
    assert report.labels == ["fail", "pass"]
    assert report.held_out_sha256 == _sha(held)


def test_s4_4_eval_calls_the_judge_once_per_item(tmp_path):
    from workbench.eval_harness.calibration import run_calibration_eval

    held, lock = _locked_held_out(tmp_path, dict(zip(IDS, HUMAN)))
    judge = _RecordingJudge()
    run_calibration_eval(held, lock, judge)
    assert sorted(judge.called_with) == IDS


def test_s4_4_eval_without_a_lock_raises_and_never_calls_the_judge(tmp_path):
    from workbench.eval_harness.calibration import CalibrationLockError, run_calibration_eval

    held, lock = _locked_held_out(tmp_path, dict(zip(IDS, HUMAN)))
    lock.unlink()
    judge = _RecordingJudge()
    with pytest.raises(CalibrationLockError):
        run_calibration_eval(held, lock, judge)
    assert judge.called_with == []


def test_s4_4_eval_after_a_one_byte_edit_raises_and_never_calls_the_judge(tmp_path):
    from workbench.eval_harness.calibration import CalibrationLockError, run_calibration_eval

    held, lock = _locked_held_out(tmp_path, dict(zip(IDS, HUMAN)))
    data = bytearray(held.read_bytes())
    data[len(data) // 2] ^= 0x01
    held.write_bytes(bytes(data))
    judge = _RecordingJudge()
    with pytest.raises(CalibrationLockError):
        run_calibration_eval(held, lock, judge)
    assert judge.called_with == []


def test_s4_4_eval_with_a_null_label_raises_and_never_calls_the_judge(tmp_path):
    from workbench.eval_harness.calibration import CalibrationLockError, run_calibration_eval

    labels = dict(zip(IDS, HUMAN))
    labels[IDS[3]] = None
    held, lock = _locked_held_out(tmp_path, labels)
    judge = _RecordingJudge()
    with pytest.raises(CalibrationLockError) as info:
        run_calibration_eval(held, lock, judge)
    assert IDS[3] in str(info.value)
    assert judge.called_with == []


def _run_cli(argv: list[str]) -> int:
    """A refusal may be a non-zero return, SystemExit or a lock/exists error."""
    from workbench import cli
    from workbench.eval_harness.calibration import CalibrationLockError

    try:
        rc = cli.main(argv)
    except (CalibrationLockError, FileExistsError):
        return 1
    except SystemExit as exc:
        return 0 if exc.code in (None, 0) else 1
    return int(rc or 0)


@pytest.fixture
def cal_paths(tmp_path, monkeypatch):
    root = tmp_path / "data"
    shutil.copytree(DATA_DIR, root, ignore=shutil.ignore_patterns("calibration"))
    for module_name in ("workbench.corpus", "workbench.eval_harness.calibration", "workbench.cli"):
        monkeypatch.setattr(importlib.import_module(module_name), "data_dir", lambda: root, raising=False)
    from workbench.eval_harness.calibration import calibration_paths

    tune, held_out, lock = calibration_paths()
    assert root in tune.parents, "calibration_paths() must follow data_dir()"
    tune.parent.mkdir(parents=True, exist_ok=True)
    return tune, held_out, lock


def _write_held_out(path: Path, *, complete: bool) -> None:
    from workbench.eval_harness.calibration import write_items

    items = _items(4)
    labeled = [i.model_copy(update={"label": "pass" if n % 2 else "fail"}) for n, i in enumerate(items)]
    if not complete:
        labeled[2] = labeled[2].model_copy(update={"label": None})
    write_items(path, labeled)


def test_s4_4_cli_lock_refuses_when_a_held_out_label_is_null(cal_paths):
    _, held, lock = cal_paths
    _write_held_out(held, complete=False)
    assert _run_cli(["calibrate", "--action", "lock"]) != 0
    assert not lock.exists()


def test_s4_4_cli_lock_succeeds_when_all_labels_are_present(cal_paths):
    from workbench.eval_harness.calibration import verify_held_out_lock

    _, held, lock = cal_paths
    _write_held_out(held, complete=True)
    assert _run_cli(["calibrate", "--action", "lock"]) == 0
    assert lock.is_file()
    assert verify_held_out_lock(held, lock) == _sha(held)


def test_s4_4_cli_lock_refuses_when_a_lock_already_exists(cal_paths):
    _, held, lock = cal_paths
    _write_held_out(held, complete=True)
    lock.write_bytes(b"pre-existing lock sentinel\n")
    assert _run_cli(["calibrate", "--action", "lock"]) != 0
    assert lock.read_bytes() == b"pre-existing lock sentinel\n"


def test_s4_4_cli_lock_twice_refuses_the_second_time_and_keeps_the_first_lock(cal_paths):
    _, held, lock = cal_paths
    _write_held_out(held, complete=True)
    assert _run_cli(["calibrate", "--action", "lock"]) == 0
    first = lock.read_bytes()
    assert _run_cli(["calibrate", "--action", "lock"]) != 0
    assert lock.read_bytes() == first


def test_s4_4_cli_status_prints_json_with_the_specified_keys_and_locked_flag(cal_paths, capsys):
    _, held, lock = cal_paths
    _write_held_out(held, complete=True)

    assert _run_cli(["calibrate", "--action", "status"]) == 0
    before = json.loads(capsys.readouterr().out)
    assert set(before) == {"tune", "held_out", "labeled", "locked"}
    assert before["locked"] is False

    assert _run_cli(["calibrate", "--action", "lock"]) == 0
    capsys.readouterr()
    assert _run_cli(["calibrate", "--action", "status"]) == 0
    after = json.loads(capsys.readouterr().out)
    assert after["locked"] is True


def _gateway_responder(path: str, body):
    if ":generateContent" in path:
        schema_text = json.dumps((body or {}).get("generationConfig", {}))
        if "abstention_correct" in schema_text:
            payload = {"faithful": True, "abstention_correct": True, "rationale": "stub"}
        else:
            payload = {"answer": "ABSTAIN", "abstained": True, "citations": []}
        return 200, {
            "candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(payload)}]}, "finishReason": "STOP"}]
        }
    values = [1.0] + [0.0] * (DIMS - 1)
    return 200, {"embeddings": [{"values": values}], "embedding": {"values": values}}


@pytest.fixture(scope="module")
def embedded_db(seeded_scratch_db):
    import psycopg

    from workbench.corpus import embed_missing

    with psycopg.connect(seeded_scratch_db.owner_dsn) as conn:
        embed_missing(conn, fake_embed)
        conn.commit()
    return seeded_scratch_db


@pytest.fixture
def stub_gateway(embedded_db, monkeypatch):
    monkeypatch.setenv("OWNER_DATABASE_URL", embedded_db.owner_dsn)
    monkeypatch.setenv("DATABASE_URL", embedded_db.app_dsn)
    with StubGateway(_gateway_responder) as stub:
        monkeypatch.setenv("REPLAY_CACHE_URL", stub.url)
        monkeypatch.setenv("REPLAY_CLIENT_KEY", "eval-suite-v1")
        yield stub


def test_s4_4_cli_generate_writes_disjoint_unlabeled_tune_and_held_out_files(cal_paths, stub_gateway):
    from workbench.corpus import load_golden_cases
    from workbench.eval_harness.calibration import read_items

    tune_path, held_path, lock = cal_paths
    assert _run_cli(["calibrate", "--action", "generate"]) == 0

    tune, held_out = read_items(tune_path), read_items(held_path)
    expected = {f"{c.case_id}:{v}" for c in load_golden_cases() for v in VARIANTS}
    assert {i.item_id for i in tune} | {i.item_id for i in held_out} == expected
    assert len(tune) + len(held_out) == len(expected)
    assert {i.case_id for i in tune}.isdisjoint({i.case_id for i in held_out})
    assert tune and held_out
    assert all(i.label is None for i in tune + held_out)
    assert not lock.exists()


def test_s4_4_cli_generate_uses_replay_mode_only(cal_paths, stub_gateway):
    assert _run_cli(["calibrate", "--action", "generate"]) == 0
    assert stub_gateway.requests
    assert {headers.get("x-replay-mode") for _, headers, _ in stub_gateway.requests} == {"replay"}


@pytest.mark.parametrize("existing", [("tune",), ("held_out",), ("tune", "held_out")], ids="+".join)
def test_s4_4_cli_generate_refuses_to_overwrite_existing_files(cal_paths, stub_gateway, existing):
    tune, held, _ = cal_paths
    targets = {"tune": tune, "held_out": held}
    for name in existing:
        targets[name].write_bytes(b"existing content sentinel\n")

    assert _run_cli(["calibrate", "--action", "generate"]) != 0
    for name in existing:
        assert targets[name].read_bytes() == b"existing content sentinel\n"
