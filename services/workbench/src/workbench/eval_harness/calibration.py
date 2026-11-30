from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Callable, Sequence

from workbench.corpus import data_dir
from workbench.models import CalibrationItem, CalibrationReport, JudgeVerdict

CALIBRATION_LABELS: tuple[str, str] = ("fail", "pass")
SPLIT_SEED: int = 20261129  # fixed so the tune/held-out split is reproducible


class CalibrationLockError(RuntimeError):
    pass


class CalibrationGateError(RuntimeError):
    pass


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_held_out_file(held_out_path: Path, lock_path: Path) -> str:
    src = Path(held_out_path)
    dst = Path(lock_path)
    if not src.is_file():
        raise CalibrationLockError(f"Held-out file does not exist: {src}")
    digest = _sha256_file(src)
    dst.write_text(
        json.dumps({"file": src.name, "sha256": digest}, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return digest


def verify_held_out_lock(held_out_path: Path, lock_path: Path) -> str:
    src = Path(held_out_path)
    lock = Path(lock_path)
    if not src.is_file():
        raise CalibrationLockError(f"Held-out file missing: {src}")
    if not lock.is_file():
        raise CalibrationLockError(f"Held-out lock file missing: {lock}")
    try:
        meta = json.loads(lock.read_text(encoding="utf-8"))
        expected = meta["sha256"]
    except (ValueError, KeyError, TypeError) as exc:
        raise CalibrationLockError(f"Malformed lock file {lock}: {exc}") from exc

    actual = _sha256_file(src)
    if actual != expected:
        raise CalibrationLockError(
            f"Held-out labels tampered after lock: expected {expected}, got {actual}"
        )
    return actual


def compute_confusion_and_kappa(
    human_labels: Sequence[str],
    judge_labels: Sequence[str],
    label_space: Sequence[str],
) -> tuple[list[list[int]], float]:
    if len(human_labels) != len(judge_labels):
        raise ValueError("human_labels and judge_labels must have identical length")
    if not human_labels:
        raise ValueError("At least one labeled example is required")
    if not label_space:
        raise ValueError("label_space must be non-empty")

    index = {label: i for i, label in enumerate(label_space)}
    k = len(label_space)
    matrix = [[0 for _ in range(k)] for _ in range(k)]

    for h, j in zip(human_labels, judge_labels, strict=True):
        if h not in index or j not in index:
            raise ValueError(f"Label outside label_space: {(h, j)!r}")
        matrix[index[h]][index[j]] += 1

    n = sum(sum(row) for row in matrix)
    row_sums = [sum(matrix[i][j] for j in range(k)) for i in range(k)]
    col_sums = [sum(matrix[i][j] for i in range(k)) for j in range(k)]

    diag = sum(matrix[i][i] for i in range(k))
    off_observed = n - diag
    off_expected = n - (sum(row_sums[i] * col_sums[i] for i in range(k)) / n)
    if off_expected == 0.0:
        return matrix, 1.0
    kappa = 1.0 - (off_observed / off_expected)
    return matrix, kappa


def calibration_paths(data: Path | None = None) -> tuple[Path, Path, Path]:
    base = (data or data_dir()) / "calibration"
    return base / "tune.jsonl", base / "held_out.jsonl", base / "held_out.lock.json"


def split_by_case(
    items: Sequence[CalibrationItem],
    *,
    seed: int,
    held_out_fraction: float = 0.3,
) -> tuple[list[CalibrationItem], list[CalibrationItem]]:
    # Whole cases go to one side so baseline/candidate items of a case never straddle the split.
    case_ids = sorted({item.case_id for item in items})
    shuffled = list(case_ids)
    random.Random(seed).shuffle(shuffled)
    n_held = max(1, round(len(case_ids) * held_out_fraction)) if case_ids else 0
    held_cases = set(shuffled[:n_held])
    ordered = sorted(items, key=lambda item: item.item_id)
    tune = [item for item in ordered if item.case_id not in held_cases]
    held = [item for item in ordered if item.case_id in held_cases]
    return tune, held


def write_items(path: Path, items: Sequence[CalibrationItem]) -> None:
    lines = [item.model_dump_json() for item in sorted(items, key=lambda item: item.item_id)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def read_items(path: Path) -> list[CalibrationItem]:
    text = Path(path).read_text(encoding="utf-8")
    return [CalibrationItem.model_validate_json(line) for line in text.splitlines() if line.strip()]


def check_labels_complete(items: Sequence[CalibrationItem]) -> None:
    missing = [item.item_id for item in items if item.label is None]
    if missing:
        raise CalibrationLockError(f"Unlabeled held-out items: {', '.join(missing)}")


def lock_calibration(held_out_path: Path, lock_path: Path) -> str:
    if Path(lock_path).exists():
        raise CalibrationLockError(f"Lock already exists, delete it by hand to re-lock: {lock_path}")
    check_labels_complete(read_items(held_out_path))
    return lock_held_out_file(held_out_path, lock_path)


def generate_split_files(
    items: Sequence[CalibrationItem],
    tune_path: Path,
    held_out_path: Path,
    *,
    seed: int,
) -> tuple[int, int]:
    for path in (tune_path, held_out_path):
        if Path(path).exists():
            raise FileExistsError(f"Refusing to overwrite calibration file: {path}")
    unlabeled = [item.model_copy(update={"label": None}) for item in items]
    tune, held = split_by_case(unlabeled, seed=seed)
    write_items(tune_path, tune)
    write_items(held_out_path, held)
    return len(tune), len(held)


def run_calibration_eval(
    held_out_path: Path,
    lock_path: Path,
    judge: Callable[[CalibrationItem], JudgeVerdict],
) -> CalibrationReport:
    # The lock is verified before any judge call.
    held_out_sha = verify_held_out_lock(held_out_path, lock_path)
    items = read_items(held_out_path)
    check_labels_complete(items)
    human: list[str] = []
    judged: list[str] = []
    for item in items:
        verdict = judge(item)
        judged.append("pass" if verdict.faithful else "fail")
        human.append(item.label or "")
    matrix, kappa = compute_confusion_and_kappa(human, judged, CALIBRATION_LABELS)
    return CalibrationReport(
        n=len(items),
        labels=list(CALIBRATION_LABELS),
        matrix=matrix,
        cohens_kappa=kappa,
        held_out_sha256=held_out_sha,
    )
