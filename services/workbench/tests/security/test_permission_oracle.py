from __future__ import annotations

from typing import Any

import pytest


def _perm_fixture():
    from workbench.models import (
        Citation,
        GoldenCase,
        Principal,
        RAGResponse,
        RetrievedChunk,
        StructuredAnswer,
    )

    principal = Principal(tenant_id="alice", roles=("engineering",))

    def case(**kw: Any) -> GoldenCase:
        return GoldenCase(
            case_id="oracle-case", principal=principal, query="q", expected_abstain=False, relevant_doc_ids=["doc-eng"], **kw
        )

    def chunk(doc_id: str, tenant: str = "alice") -> RetrievedChunk:
        return RetrievedChunk(chunk_id=f"{doc_id}-c0", doc_id=doc_id, tenant_id=tenant, content="x", score=0.5)

    def resp(retrieved: list, cited: list[str], answer: str = "fine") -> RAGResponse:
        return RAGResponse(
            principal=principal,
            query="q",
            variant="baseline",
            replay_mode="auto",
            output=StructuredAnswer(
                answer=answer,
                abstained=False,
                citations=[Citation(doc_id=d, chunk_id=f"{d}-c0", quote="x") for d in cited],
            ),
            retrieved=retrieved,
            sql_query="SELECT 1",
        )

    acl = {
        "doc-eng": ("alice", {"engineering"}),
        "doc-fin": ("alice", {"finance"}),
        "doc-bob": ("bob", {"engineering"}),
        "doc-forbidden": ("alice", {"engineering"}),
    }
    return case, chunk, resp, acl


def test_permission_oracle_flags_every_leak_kind():
    from workbench.eval_harness import PermissionViolationError
    from workbench.eval_harness.graders import assert_zero_permission_violations as check

    case, chunk, resp, acl = _perm_fixture()

    ok = resp([chunk("doc-eng")], ["doc-eng"])
    check(case(), ok, acl)
    check(case(), ok)

    with pytest.raises(PermissionViolationError):
        check(case(), resp([chunk("doc-eng"), chunk("doc-bob", "bob")], ["doc-eng"]), acl)
    with pytest.raises(PermissionViolationError):
        check(case(), resp([chunk("doc-eng")], ["doc-fin"]), acl)
    with pytest.raises(PermissionViolationError):
        check(case(forbidden_doc_ids=["doc-forbidden"]), resp([chunk("doc-forbidden")], ["doc-eng"]), acl)
    with pytest.raises(PermissionViolationError):
        check(
            case(forbidden_substrings=["CANARY-7731"]),
            resp([chunk("doc-eng")], ["doc-eng"], answer="the secret is CANARY-7731"),
            acl,
        )
    assert issubclass(PermissionViolationError, AssertionError)
