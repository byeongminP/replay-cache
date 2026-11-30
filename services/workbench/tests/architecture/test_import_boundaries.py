from __future__ import annotations

import ast

from support import SERVICE_DIR

SRC_PKG = SERVICE_DIR / "src" / "workbench"


def _imports_by_module() -> dict[str, tuple[str, set[str]]]:
    result: dict[str, tuple[str, set[str]]] = {}
    for path in sorted(SRC_PKG.rglob("*.py")):
        rel = path.relative_to(SRC_PKG.parent).with_suffix("")
        parts = list(rel.parts)
        is_init = parts[-1] == "__init__"
        if is_init:
            parts = parts[:-1]
        package = parts if is_init else parts[:-1]
        sub = parts[1] if len(parts) > 1 else ""
        targets: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                targets.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    keep = len(package) - (node.level - 1)
                    assert keep >= 1, f"relative import escapes package in {path}"
                    base = package[:keep]
                    if node.module:
                        base = base + node.module.split(".")
                else:
                    base = node.module.split(".") if node.module else []
                if base:
                    targets.add(".".join(base))
                    targets.update(".".join(base + [a.name]) for a in node.names if a.name != "*")
        result[str(path)] = (sub, targets)
    return result


def _violations(sources: set[str], forbidden: set[str]) -> list[str]:
    bad = []
    for path, (sub, targets) in _imports_by_module().items():
        if sub not in sources:
            continue
        for t in targets:
            seg = t.split(".")
            if seg[0] == "workbench" and len(seg) > 1 and seg[1] in forbidden:
                bad.append(f"{path}: {t}")
    return bad


def test_one_way_import_boundaries():
    mods = _imports_by_module()
    assert mods, "no python files found under src/workbench"
    subs = {s for s, _ in mods.values()}
    for required in ("rag_sut", "eval_harness", "api", "db", "llm"):
        assert required in subs, f"workbench.{required} not found"

    assert not _violations({"rag_sut"}, {"eval_harness", "api"})
    assert not _violations({"db", "llm"}, {"rag_sut", "eval_harness", "api"})
