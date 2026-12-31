"""
Research Agent for FinSight (Gate 6B).

Executes company-filtered hybrid retrieval based on a RoutingDecision,
generates a source-grounded draft answer with structured claim-level
citations, and validates all citations against retrieved chunk provenance.
"""

from __future__ import annotations

from time import perf_counter
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.agents.common import (
    DEFAULT_AGENT_TOP_K,
    Citation,
    CitedClaim,
    EvidenceChunk,
    HybridRetrieverProtocol,
    format_evidence_prompt,
    resolve_citations,
    retrieve_per_company,
    validate_agent_routing_decision,
)
from src.agents.llm import (
    DEFAULT_OPENAI_MODEL,
    LLMUsage,
    OpenAIStructuredLLM,
)
from src.agents.router import AgentType, CompanyTicker, QueryType, RoutingDecision


DEFAULT_TOP_K = DEFAULT_AGENT_TOP_K
DEFAULT_RESEARCH_MODEL = DEFAULT_OPENAI_MODEL

_BASE_SYSTEM_PROMPT = """You are the FinSight Research Agent analyzing official SEC 10-K filings.

Strict grounding rules:
1. Answer ONLY using facts explicitly supported by the provided 10-K evidence chunks.
2. Do NOT use outside knowledge, memory, or unstated assumptions.
3. Every claim in `claims` MUST cite one or more exact `chunk_id` values from the provided evidence.
4. Never fabricate or alter `chunk_id` values, dollar amounts, percentages, or filing years.
5. If the evidence is incomplete or does not answer the query, set `insufficient_evidence` to true and describe the gap in `limitations`.
"""


class LLMClaimDraft(BaseModel):
    """Raw claim structure emitted by the LLM before citation verification."""

    model_config = ConfigDict(frozen=True)

    statement: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    supporting_quote: str | None = None


class LLMResearchDraft(BaseModel):
    """Structured research draft emitted by the LLM."""

    model_config = ConfigDict(frozen=True)

    draft_answer: str
    claims: list[LLMClaimDraft] = Field(default_factory=list)
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)


class LLMGenerationResult(BaseModel):
    """Wrapper combining a parsed LLM draft with model and usage metadata."""

    model_config = ConfigDict(frozen=True)

    draft: LLMResearchDraft
    model_name: str
    usage: LLMUsage = Field(default_factory=LLMUsage)


class ResearchResult(BaseModel):
    """Verified output produced by the FinSight Research Agent."""

    model_config = ConfigDict(frozen=True)

    query: str
    query_type: QueryType
    companies: list[CompanyTicker]
    draft_answer: str
    claims: list[CitedClaim] = Field(default_factory=list)
    evidence_by_company: dict[CompanyTicker, list[EvidenceChunk]] = Field(
        default_factory=dict
    )
    retrieved_chunks: list[EvidenceChunk] = Field(default_factory=list)
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)
    missing_companies: list[CompanyTicker] = Field(default_factory=list)
    invalid_citations_removed: list[str] = Field(default_factory=list)
    ungrounded_claim_count: int = 0
    model_name: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


class ResearchLLMClient(Protocol):
    """Minimal structured generation interface required by ResearchAgent."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult: ...


class OpenAIResearchLLM(OpenAIStructuredLLM):
    """
    OpenAI-compatible structured-output generator for ResearchAgent.

    Inherits multi-provider env resolution and `json_object` fallback from
    OpenAIStructuredLLM while preserving the `generate()` interface.
    """

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult:
        draft, model_name, usage = self.generate_structured(
            schema=LLMResearchDraft,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return LLMGenerationResult(
            draft=draft,
            model_name=model_name,
            usage=usage,
        )


class ResearchAgent:
    """
    Retrieves company-filtered 10-K evidence via HybridRetriever and generates
    a source-grounded, citation-verified research draft.
    """

    def __init__(
        self,
        retriever: HybridRetrieverProtocol,
        llm_client: ResearchLLMClient | None = None,
        default_top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if default_top_k <= 0:
            raise ValueError("default_top_k must be greater than zero.")
        self._retriever = retriever
        self._llm_client = llm_client
        self._default_top_k = default_top_k

    def run(
        self,
        routing_decision: RoutingDecision,
        *,
        query: str | None = None,
        top_k: int | None = None,
    ) -> ResearchResult:
        """
        Execute company-scoped retrieval and generate a cited draft answer.

        For multi-company or comparison routing decisions, retrieval is run
        separately per company to guarantee balanced company coverage.
        """
        effective_query = (query if query is not None else routing_decision.query).strip()
        if not effective_query:
            raise ValueError("Query must not be empty.")

        validate_agent_routing_decision(
            routing_decision,
            required_agent=AgentType.RESEARCH,
            agent_label="ResearchAgent",
        )

        effective_top_k = top_k if top_k is not None else self._default_top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        retrieval_start = perf_counter()
        evidence_by_company, retrieved_chunks, missing_companies = retrieve_per_company(
            self._retriever,
            query=effective_query,
            companies=routing_decision.companies,
            top_k=effective_top_k,
        )
        retrieval_ms = round((perf_counter() - retrieval_start) * 1000.0, 3)

        if not retrieved_chunks:
            return ResearchResult(
                query=effective_query,
                query_type=routing_decision.query_type,
                companies=list(routing_decision.companies),
                draft_answer=(
                    "Insufficient evidence found in the retrieved SEC 10-K filings "
                    "to answer this query."
                ),
                claims=[],
                evidence_by_company=evidence_by_company,
                retrieved_chunks=[],
                insufficient_evidence=True,
                limitations=[
                    "No relevant chunks were retrieved for the requested company/companies."
                ],
                missing_companies=missing_companies,
                invalid_citations_removed=[],
                ungrounded_claim_count=0,
                model_name="none",
                usage=LLMUsage(),
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
            )

        llm_client = self._get_llm_client()
        system_prompt = self._build_system_prompt(routing_decision.query_type)
        user_prompt = format_evidence_prompt(
            query=effective_query,
            routing_decision=routing_decision,
            evidence_by_company=evidence_by_company,
        )

        generation_start = perf_counter()
        generation = llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        generation_ms = round((perf_counter() - generation_start) * 1000.0, 3)

        return self._verify_and_assemble(
            query=effective_query,
            routing_decision=routing_decision,
            evidence_by_company=evidence_by_company,
            retrieved_chunks=retrieved_chunks,
            missing_companies=missing_companies,
            generation=generation,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )

    def _get_llm_client(self) -> ResearchLLMClient:
        if self._llm_client is None:
            self._llm_client = OpenAIResearchLLM()
        return self._llm_client

    @staticmethod
    def _build_system_prompt(query_type: QueryType) -> str:
        guidance: list[str] = [_BASE_SYSTEM_PROMPT.strip()]

        if query_type == QueryType.SENTIMENT:
            guidance.append(
                "Query focus (Sentiment / Outlook): Focus on management commentary, "
                "stated outlook, demand expectations, headwinds, and tailwinds strictly "
                "as written in the 10-K evidence. Do not infer market sentiment beyond "
                "what is documented."
            )
        elif query_type == QueryType.COMPARISON:
            guidance.append(
                "Query focus (Comparison): Present evidence clearly for each requested "
                "company separately, and explicitly note if evidence is missing for any "
                "company rather than extrapolating."
            )
        else:
            guidance.append(
                "Query focus (Fundamental): Prioritize exact financial metrics, "
                "business segments, products/services, and operational drivers from "
                "the retrieved filings."
            )

        return "\n\n".join(guidance)

    @staticmethod
    def _verify_and_assemble(
        *,
        query: str,
        routing_decision: RoutingDecision,
        evidence_by_company: dict[CompanyTicker, list[EvidenceChunk]],
        retrieved_chunks: list[EvidenceChunk],
        missing_companies: list[CompanyTicker],
        generation: LLMGenerationResult,
        retrieval_ms: float,
        generation_ms: float,
    ) -> ResearchResult:
        evidence_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}

        verified_claims: list[CitedClaim] = []
        invalid_citations_removed: list[str] = []
        seen_invalid: set[str] = set()
        ungrounded_claim_count = 0

        for claim_draft in generation.draft.claims:
            citations, dropped = resolve_citations(
                claim_draft.cited_chunk_ids,
                evidence_by_id=evidence_by_id,
                quote=claim_draft.supporting_quote,
            )

            for chunk_id in dropped:
                if chunk_id not in seen_invalid:
                    seen_invalid.add(chunk_id)
                    invalid_citations_removed.append(chunk_id)

            is_grounded = bool(citations)
            if not is_grounded:
                ungrounded_claim_count += 1

            verified_claims.append(
                CitedClaim(
                    statement=claim_draft.statement,
                    citations=citations,
                    is_grounded=is_grounded,
                    dropped_invalid_chunk_ids=dropped,
                )
            )

        limitations = list(generation.draft.limitations)
        if missing_companies:
            limitations.append(
                "No evidence chunks were retrieved for: "
                + ", ".join(c.value for c in missing_companies)
                + "."
            )
        if ungrounded_claim_count > 0:
            limitations.append(
                f"{ungrounded_claim_count} claim(s) lacked valid retrieved chunk citations."
            )

        insufficient_evidence = generation.draft.insufficient_evidence or bool(
            missing_companies
        )

        return ResearchResult(
            query=query,
            query_type=routing_decision.query_type,
            companies=list(routing_decision.companies),
            draft_answer=generation.draft.draft_answer,
            claims=verified_claims,
            evidence_by_company=evidence_by_company,
            retrieved_chunks=retrieved_chunks,
            insufficient_evidence=insufficient_evidence,
            limitations=limitations,
            missing_companies=missing_companies,
            invalid_citations_removed=invalid_citations_removed,
            ungrounded_claim_count=ungrounded_claim_count,
            model_name=generation.model_name,
            usage=generation.usage,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )
