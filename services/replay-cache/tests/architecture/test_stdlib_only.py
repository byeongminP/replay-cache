from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

from support import PACKAGE_DIR, SERVICE_DIR

DOCKERFILE = SERVICE_DIR / "Dockerfile"
FORBIDDEN_NAMES = {"OrderedDict", "lru_cache"}
EXPECTED_MODULES = {
    "__init__", "__main__", "app", "config", "models", "keys", "records", "routing", "upstream",
    "request_log", "gateway", "control", "server", "lru", "wal", "engine",
}  # fmt: skip


def _scan_source(source: str, filename: str = "<src>") -> list[str]:
    problems: list[str] = []
    allowed = set(sys.stdlib_module_names) | {"replay_cache"}
    tree = ast.parse(source, filename=filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in allowed:
                    problems.append(f"{filename}:{node.lineno} import {alias.name}")
                if alias.name.split(".")[-1] in FORBIDDEN_NAMES:
                    problems.append(f"{filename}:{node.lineno} forbidden name {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").split(".")[0] not in allowed:
                problems.append(f"{filename}:{node.lineno} from {node.module} import ...")
            for alias in node.names:
                if alias.name in FORBIDDEN_NAMES:
                    problems.append(f"{filename}:{node.lineno} forbidden name {alias.name}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"{filename}:{node.lineno} forbidden name {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            problems.append(f"{filename}:{node.lineno} forbidden attribute {node.attr}")
        elif isinstance(node, ast.Call):
            fn = node.func
            dynamic = (isinstance(fn, ast.Name) and fn.id == "__import__") or (
                isinstance(fn, ast.Attribute) and fn.attr == "import_module"
            )
            if dynamic and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                if node.args[0].value.split(".")[0] not in allowed:
                    problems.append(f"{filename}:{node.lineno} dynamic import {node.args[0].value}")
    return problems


def test_scanner_detects_violations():
    """Guards against a vacuous pass of the scan tests."""
    assert _scan_source("import requests\n")
    assert _scan_source("from yaml import safe_load\n")
    assert _scan_source("import os, numpy.linalg\n")
    assert _scan_source("from collections import OrderedDict\n")
    assert _scan_source("import functools\n@functools.lru_cache\ndef f(): ...\n")
    assert _scan_source("from functools import lru_cache\n")
    assert _scan_source("import importlib\nimportlib.import_module('requests')\n")
    assert not _scan_source("import os\nfrom . import models\nfrom .keys import cache_key\nfrom replay_cache import x\n")


def test_package_layout_present():
    assert PACKAGE_DIR.is_dir(), "services/replay-cache/replay_cache/ is missing"
    present = {p.stem for p in PACKAGE_DIR.glob("*.py")}
    missing = EXPECTED_MODULES - present
    assert not missing, f"missing modules in replay_cache/: {sorted(missing)}"


def test_only_stdlib_imports_and_no_forbidden_references():
    files = sorted(PACKAGE_DIR.rglob("*.py"))
    assert files, "no python files under replay_cache/"
    problems: list[str] = []
    for path in files:
        problems.extend(_scan_source(path.read_text(encoding="utf-8"), str(path.relative_to(SERVICE_DIR))))
    assert not problems, "stdlib-only / hand-written-LRU policy violated:\n" + "\n".join(problems)


def _logical_lines(path: Path) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    buf = ""
    start = 0
    for i, raw in enumerate(path.read_text().splitlines()):
        stripped = raw.strip()
        if not buf:
            if not stripped or stripped.startswith("#"):
                continue
            start = i
        if stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
            continue
        out.append((start, (buf + stripped).strip()))
        buf = ""
    if buf:
        out.append((start, buf.strip()))
    return out


def _stages() -> dict[str, list[tuple[int, str]]]:
    stages: dict[str, list[tuple[int, str]]] = {}
    current: str | None = None
    for idx, text in _logical_lines(DOCKERFILE):
        m = re.match(r"^FROM\s+(?:--\S+\s+)*\S+(?:\s+AS\s+(\S+))?\s*$", text, re.I)
        if m:
            current = (m.group(1) or f"stage{len(stages)}").lower()
            stages[current] = [(idx, text)]
        elif current is not None:
            stages[current].append((idx, text))
    return stages


def test_dockerfile_has_runtime_and_test_stages():
    assert DOCKERFILE.is_file(), "services/replay-cache/Dockerfile missing"
    stages = _stages()
    assert "runtime" in stages, f"no 'AS runtime' stage; stages: {list(stages)}"
    assert "test" in stages, f"no 'AS test' stage; stages: {list(stages)}"
    first_from = next(iter(stages.values()))[0][1]
    assert "python:3.12" in first_from, f"base image must be python 3.12, got: {first_from}"


def test_runtime_stage_has_no_pip():
    runtime = _stages()["runtime"]
    offenders = [text for _, text in runtime if re.search(r"\bpip\d*\b", text, re.I)]
    assert not offenders, f"runtime stage must not use pip: {offenders}"
    assert not [t for _, t in runtime if "pytest" in t.lower()], "runtime stage must not mention pytest"


def test_pytest_only_in_or_after_test_stage():
    stages = _stages()
    test_start = stages["test"][0][0]
    refs = [(idx, text) for lines in stages.values() for idx, text in lines if "pytest" in text.lower()]
    assert refs, "pytest is never installed (test stage)"
    early = [text for idx, text in refs if idx < test_start]
    assert not early, f"pytest referenced before the test stage: {early}"
    outside = [text for name, lines in stages.items() if name != "test" for _, text in lines if "pytest" in text.lower()]
    assert not outside, f"pytest referenced outside the test stage: {outside}"


def test_test_stage_installs_only_pinned_pytest():
    stages = _stages()
    installs: list[str] = []
    for name, lines in stages.items():
        for _, text in lines:
            if re.search(r"\bpip\d*\s+install\b", text, re.I):
                assert name == "test", f"pip install outside the test stage ({name}): {text}"
                installs.append(text)
    assert installs, "test stage never runs pip install"
    for text in installs:
        after = re.split(r"\binstall\b", text, maxsplit=1)[1]
        args = re.split(r"&&|;|\|\|", after)[0].split()
        packages = [a for a in args if not a.startswith("-")]
        assert packages == ["pytest==9.2.0"], f"test stage must install only pytest==9.2.0, got {packages} in: {text}"
