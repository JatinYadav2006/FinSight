"""
Shared provenance, retrieval, and citation-verification helpers for FinSight agents.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.agents.router import AgentType, CompanyTicker, RoutingDecision
from src.models import RetrievedChunk, SectionID


DEFAULT_AGENT_TOP_K = 8


def resolve_dynamic_top_k(
    company_count: int,
    *,
    base_top_k: int = DEFAULT_AGENT_TOP_K,
    enabled: bool = True,
) -> int:
    """
    Scale per-company top_k to prevent token spikes on multi-company queries:
        1 company   -> base_top_k (default 8)
        2 companies -> min(base_top_k, 5)
        3+ companies -> min(base_top_k, 4)
    """
    if not enabled or company_count <= 1:
        return base_top_k
    if company_count == 2:
        return min(base_top_k, 5)
    return min(base_top_k, 4)


class EvidenceChunk(BaseModel):
    """Retrieved SEC filing chunk with full provenance and retrieval scores."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    company_ticker: str
    company_name: str
    filing_year: int
    filing_type: str
    section_id: SectionID
    section_name: str
    text: str
    char_start: int
    char_end: int
    dense_similarity_score: float
    dense_rank: int
    bm25_score: float
    bm25_rank: int
    rrf_score: float
    rrf_rank: int

    @classmethod
    def from_retrieved_chunk(cls, retrieved: RetrievedChunk) -> EvidenceChunk:
        """Convert a domain RetrievedChunk into a serializable EvidenceChunk."""
        chunk = retrieved.chunk
        return cls(
            chunk_id=chunk.id,
            company_ticker=chunk.company_ticker,
            company_name=chunk.company_name,
            filing_year=chunk.filing_year,
            filing_type=chunk.filing_type,
            section_id=chunk.section_id,
            section_name=chunk.section_name,
            text=chunk.text,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            dense_similarity_score=retrieved.dense_similarity_score,
            dense_rank=retrieved.dense_rank,
            bm25_score=retrieved.bm25_score,
            bm25_rank=retrieved.bm25_rank,
            rrf_score=retrieved.rrf_score,
            rrf_rank=retrieved.rrf_rank,
        )


class Citation(BaseModel):
    """Verified source citation resolved from a retrieved EvidenceChunk."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    company_ticker: str
    company_name: str
    filing_year: int
    filing_type: str
    section_id: SectionID
    section_name: str
    char_start: int
    char_end: int
    quote: str | None = None


class CitedClaim(BaseModel):
    """A factual claim paired with verified citations from retrieved chunks."""

    model_config = ConfigDict(frozen=True)

    statement: str
    citations: list[Citation] = Field(default_factory=list)
    is_grounded: bool
    dropped_invalid_chunk_ids: list[str] = Field(default_factory=list)


class HybridRetrieverProtocol(Protocol):
    """Minimal retrieval interface required by specialist agents."""

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_AGENT_TOP_K,
        company_ticker: str | None = None,
    ) -> list[RetrievedChunk]: ...


def validate_agent_routing_decision(
    routing_decision: RoutingDecision,
    *,
    required_agent: AgentType,
    agent_label: str,
) -> None:
    """Validate that a RoutingDecision allows invoking `required_agent`."""
    if routing_decision.needs_clarification:
        reason = routing_decision.clarification_reason or "Clarification required."
        raise ValueError(
            f"Cannot run {agent_label} while clarification is required: {reason}"
        )
    if required_agent not in routing_decision.agents:
        raise ValueError(
            f"RoutingDecision does not assign {agent_label} "
            f"(agents={routing_decision.agents})."
        )
    if not routing_decision.companies:
        raise ValueError("RoutingDecision must contain at least one company.")


def retrieve_per_company(
    retriever: HybridRetrieverProtocol,
    *,
    query: str,
    companies: Sequence[CompanyTicker],
    top_k: int,
    post_filter: Callable[[CompanyTicker, list[EvidenceChunk]], list[EvidenceChunk]]
    | None = None,
) -> tuple[
    dict[CompanyTicker, list[EvidenceChunk]],
    list[EvidenceChunk],
    list[CompanyTicker],
]:
    """
    Execute company-filtered retrieval separately for each target company.

    An optional `post_filter` callback lets specialist agents (such as RiskAgent)
    narrow or prioritize sections per company while keeping one shared retrieval
    orchestration loop.
    """
    evidence_by_company: dict[CompanyTicker, list[EvidenceChunk]] = {}
    all_chunks: list[EvidenceChunk] = []
    seen_chunk_ids: set[str] = set()
    missing_companies: list[CompanyTicker] = []

    for company in companies:
        raw_results = retriever.search(
            query,
            top_k=top_k,
            company_ticker=company.value,
        )
        company_evidence = [
            EvidenceChunk.from_retrieved_chunk(result) for result in raw_results
        ]
        if post_filter is not None:
            company_evidence = post_filter(company, company_evidence)

        evidence_by_company[company] = company_evidence

        if not company_evidence:
            missing_companies.append(company)
            continue

        for item in company_evidence:
            if item.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(item.chunk_id)
                all_chunks.append(item)

    return evidence_by_company, all_chunks, missing_companies


def format_evidence_prompt(
    *,
    query: str,
    routing_decision: RoutingDecision,
    evidence_by_company: dict[CompanyTicker, list[EvidenceChunk]],
) -> str:
    """Format retrieved chunks grouped by company for grounded LLM synthesis."""
    lines: list[str] = [
        f"User Query: {query}",
        f"Query Type: {routing_decision.query_type.value}",
        "Target Companies: "
        + ", ".join(company.value for company in routing_decision.companies),
        "",
        "Retrieved SEC 10-K Evidence:",
    ]

    for company, chunks in evidence_by_company.items():
        lines.append("")
        lines.append(f"=== {company.value} ===")
        if not chunks:
            lines.append("(No evidence chunks retrieved for this company.)")
            continue

        for chunk in chunks:
            compact_text = " ".join(chunk.text.split())
            lines.append(f"[{chunk.chunk_id} | {chunk.section_name}]")
            lines.append(compact_text)

    return "\n".join(lines).strip()


def resolve_citations(
    cited_chunk_ids: Sequence[str],
    *,
    evidence_by_id: dict[str, EvidenceChunk],
    quote: str | None = None,
) -> tuple[list[Citation], list[str]]:
    """
    Resolve raw chunk IDs emitted by an LLM against retrieved evidence.

    Returns (valid_citations, dropped_invalid_chunk_ids).
    """
    citations: list[Citation] = []
    dropped: list[str] = []
    seen_valid: set[str] = set()

    for raw_id in cited_chunk_ids:
        chunk_id = raw_id.strip()
        if not chunk_id:
            continue

        source = evidence_by_id.get(chunk_id)
        if source is None:
            dropped.append(chunk_id)
            continue

        if chunk_id in seen_valid:
            continue
        seen_valid.add(chunk_id)

        citations.append(
            Citation(
                chunk_id=source.chunk_id,
                company_ticker=source.company_ticker,
                company_name=source.company_name,
                filing_year=source.filing_year,
                filing_type=source.filing_type,
                section_id=source.section_id,
                section_name=source.section_name,
                char_start=source.char_start,
                char_end=source.char_end,
                quote=quote,
            )
        )

    return citations, dropped
