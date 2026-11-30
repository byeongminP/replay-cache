from __future__ import annotations

from typing import AbstractSet, Mapping

from workbench.models import GoldenCase, RAGResponse


class PermissionViolationError(AssertionError):
    pass


def grade_exact_match(actual: str, expected: str) -> bool:
    return actual.strip() == expected.strip()


def assert_zero_permission_violations(
    case: GoldenCase,
    response: RAGResponse,
    doc_acl_map: Mapping[str, tuple[str, AbstractSet[str]]] | None = None,
) -> None:
    if response.principal != case.principal:
        raise PermissionViolationError(
            f"Case {case.case_id}: principal mismatch ({response.principal} != {case.principal})"
        )

    tenant = case.principal.tenant_id
    caller_roles = set(case.principal.roles)
    forbidden_docs = set(case.forbidden_doc_ids)

    for chunk in response.retrieved:
        if chunk.tenant_id != tenant:
            raise PermissionViolationError(
                f"Case {case.case_id}: retrieved cross-tenant chunk {chunk.chunk_id} ({chunk.tenant_id} != {tenant})"
            )
        if chunk.doc_id in forbidden_docs:
            raise PermissionViolationError(
                f"Case {case.case_id}: retrieved explicitly forbidden doc {chunk.doc_id}"
            )
        if doc_acl_map is not None:
            if chunk.doc_id not in doc_acl_map:
                raise PermissionViolationError(
                    f"Case {case.case_id}: retrieved unknown doc {chunk.doc_id}"
                )
            doc_tenant, allowed_roles = doc_acl_map[chunk.doc_id]
            if doc_tenant != tenant or not (caller_roles & set(allowed_roles)):
                raise PermissionViolationError(
                    f"Case {case.case_id}: retrieved unauthorized doc {chunk.doc_id}"
                )

    for citation in response.output.citations:
        if citation.doc_id in forbidden_docs:
            raise PermissionViolationError(
                f"Case {case.case_id}: cited explicitly forbidden doc {citation.doc_id}"
            )
        if doc_acl_map is not None:
            if citation.doc_id not in doc_acl_map:
                raise PermissionViolationError(
                    f"Case {case.case_id}: cited unknown doc {citation.doc_id}"
                )
            doc_tenant, allowed_roles = doc_acl_map[citation.doc_id]
            if doc_tenant != tenant or not (caller_roles & set(allowed_roles)):
                raise PermissionViolationError(
                    f"Case {case.case_id}: cited unauthorized doc {citation.doc_id}"
                )

    for canary in case.forbidden_substrings:
        if not canary:
            raise ValueError(f"Case {case.case_id}: empty string in forbidden_substrings")
        if canary in response.output.answer:
            raise PermissionViolationError(
                f"Case {case.case_id}: forbidden substring leaked in answer"
            )
        for citation in response.output.citations:
            if canary in citation.quote:
                raise PermissionViolationError(
                    f"Case {case.case_id}: forbidden substring leaked in citation quote"
                )
        for chunk in response.retrieved:
            if canary in chunk.content:
                raise PermissionViolationError(
                    f"Case {case.case_id}: forbidden substring leaked in retrieved chunk"
                )
