"""
Naive dense-only RAG baseline for FinSight benchmark comparisons.

Deliberately omits:
- Query routing
- Company-specific filtering
- BM25 lexical retrieval and RRF fusion
- Specialist RiskAgent / Item 1A prioritization
- Multi-agent SynthesisAgent
"""

from __future__ import annotations

from time import perf_counter
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.agents.common import CitedClaim, EvidenceChunk, resolve_citations
from src.agents.llm import LLMUsage, StructuredMode
from src.agents.research import (
    LLMGenerationResult,
    LLMResearchDraft,
    OpenAIResearchLLM,
    ResearchLLMClient,
)
from src.agents.router import CompanyTicker, QueryType
from src.agents.synthesis import ConfidenceBreakdown, SynthesisResult
from src.retrieval.dense import DenseResult


DEFAULT_NAIVE_TOP_K = 8

_NAIVE_RAG_SYSTEM_PROMPT = """You are a financial QA assistant answering questions using the provided SEC 10-K snippets.

Rules:
1. Answer ONLY using facts explicitly stated in the provided snippets.
2. Cite exact `chunk_id` values for every claim in `claims`.
3. Never invent numbers, dates, or `chunk_id` values.
4. If the snippets do not contain enough evidence, set `insufficient_evidence` to true and note the gap in `limitations`.
"""


class DenseRetrieverProtocol(Protocol):
    """Minimal dense retrieval interface matching src.retrieval.dense.DenseRetriever."""

    def search(
        self,
        query: str,
        top_k: int = 15,
        company_ticker: str | None = None,
    ) -> list[DenseResult]: ...


class NaiveRAGResult(BaseModel):
    """Output produced by the NaiveDenseRAG baseline."""

    model_config = ConfigDict(frozen=True)

    query: str
    answer: str
    claims: list[CitedClaim] = Field(default_factory=list)
    retrieved_chunks: list[EvidenceChunk] = Field(default_factory=list)
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)
    invalid_citations_removed: list[str] = Field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    model_name: str = "none"
    usage: LLMUsage = Field(default_factory=LLMUsage)

    def to_synthesis_result(
        self,
        *,
        expected_companies: list[CompanyTicker],
        query_type: QueryType = QueryType.FUNDAMENTAL,
    ) -> SynthesisResult:
        """
        Adapt baseline output into SynthesisResult so AnswerEvaluator scores
        FinSight and NaiveDenseRAG with the exact same metrics.
        """
        evidence_by_id = {c.chunk_id: c for c in self.retrieved_chunks}
        covered = {c.company_ticker for c in self.retrieved_chunks}
        missing = [c for c in expected_companies if c.value not in covered]

        unique_citations = []
        seen_cids: set[str] = set()
        for claim in self.claims:
            for cit in claim.citations:
                if cit.chunk_id not in seen_cids:
                    seen_cids.add(cit.chunk_id)
                    unique_citations.append(cit)

        total_claims = len(self.claims)
        grounded = sum(1 for c in self.claims if c.is_grounded)
        valid_refs = sum(len(c.citations) for c in self.claims)
        dropped_refs = sum(len(c.dropped_invalid_chunk_ids) for c in self.claims)
        total_refs = valid_refs + dropped_refs
        cit_acc = (
            round((grounded / total_claims) * (valid_refs / total_refs), 4)
            if total_claims > 0 and total_refs > 0
            else 0.0
        )

        cited_chunks = [
            evidence_by_id[c.chunk_id]
            for c in unique_citations
            if c.chunk_id in evidence_by_id
        ]
        sample = cited_chunks if cited_chunks else self.retrieved_chunks
        avg_sim = (
            sum(max(0.0, min(1.0, ch.dense_similarity_score)) for ch in sample)
            / len(sample)
            if sample
            else 0.0
        )
        cov_factor = (
            max(0, len(expected_companies) - len(missing)) / len(expected_companies)
            if expected_companies
            else 0.0
        )
        rel = round(avg_sim * cov_factor, 4)
        bad_claims = sum(
            1 for c in self.claims if (not c.is_grounded) or c.dropped_invalid_chunk_ids
        )
        hall_rate = round(bad_claims / total_claims, 4) if total_claims > 0 else 0.0
        conf = (
            round(max(0.0, min(1.0, cit_acc * 0.4 + rel * 0.4 + (1.0 - hall_rate) * 0.2)), 4)
            if grounded > 0
            else 0.0
        )

        return SynthesisResult(
            query=self.query,
            query_type=query_type,
            companies=list(expected_companies),
            final_answer=self.answer,
            claims=list(self.claims),
            citations=unique_citations,
            conflicts_or_inconsistencies=[],
            confidence_score=conf,
            confidence_breakdown=ConfidenceBreakdown(
                citation_accuracy=cit_acc,
                retrieval_relevance=rel,
                hallucination_rate=hall_rate,
                confidence=conf,
            ),
            insufficient_evidence=self.insufficient_evidence or bool(missing),
            limitations=list(self.limitations),
            missing_companies=missing,
            invalid_citations_removed=list(self.invalid_citations_removed),
            ungrounded_claim_count=sum(1 for c in self.claims if not c.is_grounded),
            model_name=self.model_name,
            usage=self.usage,
            generation_ms=self.generation_ms,
        )


def _evidence_from_dense(result: DenseResult) -> EvidenceChunk:
    chunk = result.chunk
    return EvidenceChunk(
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
        dense_similarity_score=result.similarity_score,
        dense_rank=result.rank,
        bm25_score=0.0,
        bm25_rank=0,
        rrf_score=0.0,
        rrf_rank=0,
    )


class NaiveDenseRAG:
    """
    Single-stage global dense RAG baseline (top-k without routing or filters).
    """

    def __init__(
        self,
        dense_retriever: DenseRetrieverProtocol,
        llm_client: ResearchLLMClient | None = None,
        *,
        top_k: int = DEFAULT_NAIVE_TOP_K,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        structured_mode: StructuredMode | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        self._dense = dense_retriever
        self._top_k = top_k
        self._llm_client = llm_client
        self._llm_kwargs = {
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "temperature": temperature,
            "structured_mode": structured_mode,
        }

    def run(self, query: str, *, top_k: int | None = None) -> NaiveRAGResult:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty.")

        total_start = perf_counter()
        effective_k = top_k if top_k is not None else self._top_k

        retrieval_start = perf_counter()
        dense_results = self._dense.search(
            cleaned,
            top_k=effective_k,
            company_ticker=None,
        )
        retrieval_ms = round((perf_counter() - retrieval_start) * 1000.0, 3)

        evidence = [_evidence_from_dense(r) for r in dense_results]
        if not evidence:
            return NaiveRAGResult(
                query=cleaned,
                answer="Insufficient evidence retrieved.",
                claims=[],
                retrieved_chunks=[],
                insufficient_evidence=True,
                limitations=["Dense retrieval returned zero chunks."],
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                total_ms=round((perf_counter() - total_start) * 1000.0, 3),
                model_name="none",
            )

        user_lines = [f"User Query: {cleaned}", "", "Retrieved Snippets:"]
        for ch in evidence:
            user_lines.append(
                f"[chunk_id={ch.chunk_id} | company={ch.company_ticker} | "
                f"filing={ch.filing_year} {ch.filing_type} | "
                f"section={ch.section_id.value} ({ch.section_name})]"
            )
            user_lines.append(ch.text)
            user_lines.append("")

        llm = self._get_llm_client()
        gen_start = perf_counter()
        generation: LLMGenerationResult = llm.generate(
            system_prompt=_NAIVE_RAG_SYSTEM_PROMPT.strip(),
            user_prompt="\n".join(user_lines).strip(),
        )
        generation_ms = round((perf_counter() - gen_start) * 1000.0, 3)

        evidence_by_id = {c.chunk_id: c for c in evidence}
        verified_claims: list[CitedClaim] = []
        invalid_removed: list[str] = []
        seen_invalid: set[str] = set()

        for draft_claim in generation.draft.claims:
            citations, dropped = resolve_citations(
                draft_claim.cited_chunk_ids,
                evidence_by_id=evidence_by_id,
                quote=draft_claim.supporting_quote,
            )
            for cid in dropped:
                if cid not in seen_invalid:
                    seen_invalid.add(cid)
                    invalid_removed.append(cid)
            verified_claims.append(
                CitedClaim(
                    statement=draft_claim.statement,
                    citations=citations,
                    is_grounded=bool(citations),
                    dropped_invalid_chunk_ids=dropped,
                )
            )

        return NaiveRAGResult(
            query=cleaned,
            answer=generation.draft.draft_answer,
            claims=verified_claims,
            retrieved_chunks=evidence,
            insufficient_evidence=generation.draft.insufficient_evidence,
            limitations=list(generation.draft.limitations),
            invalid_citations_removed=invalid_removed,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=round((perf_counter() - total_start) * 1000.0, 3),
            model_name=generation.model_name,
            usage=generation.usage,
        )

    def _get_llm_client(self) -> ResearchLLMClient:
        if self._llm_client is None:
            self._llm_client = OpenAIResearchLLM(**self._llm_kwargs)
        return self._llm_client
