from __future__ import annotations

import re
from pathlib import Path

from support import SERVICE_DIR

REQUIREMENTS = SERVICE_DIR / "requirements.txt"
DOCKERFILE = SERVICE_DIR / "Dockerfile"


def _requirement_lines(path: Path) -> list[str]:
    out = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def _req_name(line: str) -> str:
    m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)", line)
    assert m, f"unparseable requirement line: {line!r}"
    return re.sub(r"[-_.]+", "-", m.group(1)).lower()


def test_runtime_requirements_policy():
    assert REQUIREMENTS.is_file(), "services/workbench/requirements.txt missing"
    lines = _requirement_lines(REQUIREMENTS)
    lowered = [ln.lower().replace(" ", "") for ln in lines]
    names = {_req_name(ln) for ln in lines}

    assert "google-genai==3.6.1" in lowered, "google-genai must be pinned ==3.6.1"
    for required in ("fastapi", "uvicorn", "pydantic", "httpx"):
        assert required in names, f"{required} missing from requirements.txt"
    assert any(ln.startswith("psycopg[binary]") for ln in lowered), "psycopg[binary] missing"

    excluded = {
        "langchain",
        "llama-index",
        "sqlalchemy",
        "requests",
        "pgvector",
        "numpy",
        "scikit-learn",
        "pytest",
    }
    offenders = {n for n in names if n in excluded or n.startswith(("langchain-", "llama-index-", "pytest-"))}
    assert not offenders, f"excluded packages in runtime requirements: {sorted(offenders)}"
    assert not any(ln.startswith(("-r", "--requirement")) for ln in lines), (
        "runtime requirements.txt must not include dev requirements"
    )


def test_dev_requirements_only_installed_in_test_stage():
    assert DOCKERFILE.is_file(), "services/workbench/Dockerfile missing"
    lines = DOCKERFILE.read_text().splitlines()
    runtime_idx = [i for i, ln in enumerate(lines) if re.search(r"\bAS\s+runtime\b", ln, re.I)]
    test_idx = [i for i, ln in enumerate(lines) if re.search(r"\bAS\s+test\b", ln, re.I)]
    assert runtime_idx, "Dockerfile lacks 'AS runtime' stage"
    assert test_idx, "Dockerfile lacks 'AS test' stage"
    assert runtime_idx[0] < test_idx[0]

    dev_refs = [i for i, ln in enumerate(lines) if "requirements-dev.txt" in ln]
    assert dev_refs, "requirements-dev.txt is never installed (test stage)"
    assert all(i > test_idx[0] for i in dev_refs), (
        "requirements-dev.txt referenced before/outside the 'AS test' stage"
    )
