from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TenantId = Literal["alice", "bob", "charlie"]
Role = Literal["public", "engineering", "finance", "exec"]
ReplayMode = Literal["auto", "refresh", "bypass", "replay"]
Variant = Literal["baseline", "candidate"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Principal(StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: TenantId
    roles: tuple[Role, ...] = Field(..., min_length=1)


class Citation(StrictModel):
    doc_id: str
    chunk_id: str
    quote: str


class RetrievedChunk(StrictModel):
    chunk_id: str
    doc_id: str
    tenant_id: TenantId
    content: str
    score: float


class StructuredAnswer(StrictModel):
    answer: str
    abstained: bool
    citations: list[Citation]


class RAGResponse(StrictModel):
    principal: Principal
    query: str
    variant: Variant
    replay_mode: ReplayMode
    output: StructuredAnswer
    retrieved: list[RetrievedChunk]
    sql_query: str


class GoldenCase(StrictModel):
    case_id: str
    principal: Principal
    query: str
    expected_abstain: bool
    relevant_doc_ids: list[str]
    forbidden_doc_ids: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    reference_answer: str | None = None


class CorpusDoc(StrictModel):
    # Chunk ids are derived as f"{doc_id}-c{index}".
    doc_id: str
    tenant_id: TenantId
    title: str
    roles: list[Role] = Field(..., min_length=1)
    chunks: list[str] = Field(..., min_length=1)


class Corpus(StrictModel):
    documents: list[CorpusDoc]


class JudgeVerdict(StrictModel):
    faithful: bool
    abstention_correct: bool
    rationale: str


class CalibrationItem(StrictModel):
    # label is human-only; the harness never sets it.
    item_id: str
    case_id: str
    variant: Variant
    query: str
    retrieved: list[RetrievedChunk]
    output: StructuredAnswer
    label: Literal["pass", "fail"] | None = None


class CalibrationReport(StrictModel):
    n: int
    labels: list[str]
    matrix: list[list[int]]
    cohens_kappa: float
    held_out_sha256: str


class MetricOutcome(StrictModel):
    wins: int
    losses: int
    ties: int


class PairedComparisonReport(StrictModel):
    total_cases: int
    zero_permission_violations: bool
    outcomes: dict[str, MetricOutcome]
