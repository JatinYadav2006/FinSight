"""
Pydantic request/response schemas for the FinSight FastAPI backend.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agents.common import Citation, CitedClaim
from src.agents.llm import LLMUsage, StructuredMode
from src.agents.pipeline import PipelineTiming
from src.agents.router import CompanyTicker, RoutingDecision
from src.agents.synthesis import ConfidenceBreakdown, ConflictReport
from src.evaluation.evaluator import EvaluationReport


class QueryRequest(BaseModel):
    """Incoming financial intelligence query payload."""

    query: str = Field(..., min_length=1, description="User financial or business question.")
    company_filters: list[str] | None = Field(
        default=None,
        description="Optional explicit company ticker/name filters (e.g. ['MSFT', 'GOOGL']).",
    )
    top_k: int = Field(
        default=8,
        ge=1,
        le=15,
        description="Maximum retrieved chunks per company.",
    )
    run_evaluation: bool = Field(
        default=True,
        description="Schedule non-blocking post-hoc evaluation after returning the answer.",
    )
    # Optional BYOK overrides (never persisted, logged, or echoed back in responses).
    llm_api_key: str | None = Field(default=None, repr=False)
    llm_base_url: str | None = Field(default=None)
    llm_model: str | None = Field(default=None)
    llm_structured_mode: StructuredMode | None = Field(default=None)


class CompanyInfo(BaseModel):
    """Supported company metadata exposed by GET /companies."""

    model_config = ConfigDict(frozen=True)

    ticker: CompanyTicker
    company_name: str
    filing_year: int | None = None
    filing_type: str = "10-K"
    chunk_count: int = 0
    sections: list[str] = Field(default_factory=list)


class CompaniesResponse(BaseModel):
    """Response payload for GET /companies."""

    model_config = ConfigDict(frozen=True)

    companies: list[CompanyInfo]
    total_chunks: int = 0
    corpus_sha256: str | None = None


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"
    chroma_ready: bool
    corpus_chunks: int = 0


class QueryResponse(BaseModel):
    """Response payload for POST /query."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    query: str
    status: Literal["completed", "needs_clarification"]
    routing_decision: RoutingDecision
    final_answer: str | None = None
    claims: list[CitedClaim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    conflicts_or_inconsistencies: list[ConflictReport] = Field(default_factory=list)
    confidence_score: float | None = None
    confidence_breakdown: ConfidenceBreakdown | None = None
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)
    missing_companies: list[CompanyTicker] = Field(default_factory=list)
    clarification_reason: str | None = None
    timing: PipelineTiming
    total_usage: LLMUsage = Field(default_factory=LLMUsage)
    evaluation_status: Literal["pending", "skipped", "completed"] = "skipped"


class EvaluationStatusResponse(BaseModel):
    """Response payload for GET /evaluations/{request_id}."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    status: Literal["pending", "completed", "not_found", "failed"]
    report: EvaluationReport | None = None
    error: str | None = None
