"""
Risk Agent for FinSight (Gate 6C).

Focuses on SEC Item 1A (Risk Factors) disclosures, retrieves company-scoped
risk evidence via HybridRetriever, identifies material risks with supporting
quotes and verified citations, and avoids conflating disclosed risks with
quantified realization probabilities.
"""

from __future__ import annotations

from enum import StrEnum
from time import perf_counter
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.agents.common import (
    DEFAULT_AGENT_TOP_K,
    Citation,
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
from src.models import SectionID


DEFAULT_TOP_K = DEFAULT_AGENT_TOP_K
DEFAULT_RISK_CANDIDATE_K = 15
DEFAULT_RISK_MODEL = DEFAULT_OPENAI_MODEL

_RISK_SYSTEM_PROMPT = """You are the FinSight Risk Agent analyzing official SEC 10-K filings, with primary focus on Item 1A (Risk Factors).

Strict grounding and risk-analysis rules:
1. Focus on material risks explicitly disclosed in the provided SEC 10-K evidence (prioritizing Item 1A Risk Factors).
2. Answer ONLY using facts, quotes, and risk disclosures present in the provided chunks.
3. Preserve specific filing terminology, named risks, regulatory frameworks, and concrete operational phrases (e.g., "lead times", "reputational harm", "export controls", "outsourcing partners") naturally in summaries rather than replacing them with vague abstractions. Retain quantitative figures when disclosed.
4. Every item in `material_risks` MUST cite one or more exact `chunk_id` values from the provided evidence and include concise verbatim `supporting_quotes` when available.
5. Do NOT confuse a risk mentioned in a filing with a quantified probability that the risk will materialize. NEVER invent numerical probabilities, likelihood percentages, or severity ratings unless explicitly stated in the filing.
6. In `disclosure_framing`, describe qualitatively how the filing frames the risk (e.g., "Disclosed as a potential material risk factor; no probability quantified").
7. If evidence is missing or insufficient for any requested company, set `insufficient_evidence` to true and describe the gap in `limitations`.
"""


class RiskCategory(StrEnum):
    """Controlled risk taxonomy for structured Item 1A analysis."""

    OPERATIONAL = "operational"
    SUPPLY_CHAIN = "supply_chain"
    COMPETITIVE = "competitive"
    REGULATORY_LEGAL = "regulatory_legal"
    CYBERSECURITY = "cybersecurity"
    MACROECONOMIC = "macroeconomic"
    FINANCIAL = "financial"
    AI_TECHNOLOGY = "ai_technology"
    OTHER = "other"


class MaterialRiskItem(BaseModel):
    """A material risk factor backed by supporting quotes and verified citations."""

    model_config = ConfigDict(frozen=True)

    company_ticker: str
    title: str
    category: RiskCategory
    summary: str
    disclosure_framing: str
    supporting_quotes: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    is_grounded: bool
    dropped_invalid_chunk_ids: list[str] = Field(default_factory=list)


class LLMRiskItemDraft(BaseModel):
    """Raw risk item emitted by the LLM before citation verification."""

    model_config = ConfigDict(frozen=True)

    company_ticker: str
    title: str
    category: RiskCategory = RiskCategory.OTHER
    summary: str
    disclosure_framing: str
    supporting_quotes: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)


class LLMRiskDraft(BaseModel):
    """Structured risk analysis emitted by the LLM."""

    model_config = ConfigDict(frozen=True)

    risk_summary: str
    material_risks: list[LLMRiskItemDraft] = Field(default_factory=list)
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)


class RiskGenerationResult(BaseModel):
    """Wrapper combining a parsed LLM risk draft with model and usage metadata."""

    model_config = ConfigDict(frozen=True)

    draft: LLMRiskDraft
    model_name: str
    usage: LLMUsage = Field(default_factory=LLMUsage)


class RiskResult(BaseModel):
    """Verified output produced by the FinSight Risk Agent."""

    model_config = ConfigDict(frozen=True)

    query: str
    query_type: QueryType
    companies: list[CompanyTicker]
    risk_summary: str
    material_risks: list[MaterialRiskItem] = Field(default_factory=list)
    evidence_by_company: dict[CompanyTicker, list[EvidenceChunk]] = Field(
        default_factory=dict
    )
    retrieved_chunks: list[EvidenceChunk] = Field(default_factory=list)
    item_1a_chunk_count: int = 0
    fallback_non_item_1a_companies: list[CompanyTicker] = Field(default_factory=list)
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)
    missing_companies: list[CompanyTicker] = Field(default_factory=list)
    invalid_citations_removed: list[str] = Field(default_factory=list)
    ungrounded_risk_count: int = 0
    model_name: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


class RiskLLMClient(Protocol):
    """Minimal structured generation interface required by RiskAgent."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> RiskGenerationResult: ...


class OpenAIRiskLLM(OpenAIStructuredLLM):
    """
    OpenAI-compatible structured-output generator for RiskAgent.

    Inherits multi-provider env resolution and `json_object` fallback from
    OpenAIStructuredLLM.
    """

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> RiskGenerationResult:
        draft, model_name, usage = self.generate_structured(
            schema=LLMRiskDraft,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return RiskGenerationResult(
            draft=draft,
            model_name=model_name,
            usage=usage,
        )


class RiskAgent:
    """
    Retrieves company-filtered risk evidence (prioritizing SEC Item 1A) and
    produces a structured, citation-verified material risk analysis.
    """

    def __init__(
        self,
        retriever: HybridRetrieverProtocol,
        llm_client: RiskLLMClient | None = None,
        default_top_k: int = DEFAULT_TOP_K,
        candidate_top_k: int = DEFAULT_RISK_CANDIDATE_K,
    ) -> None:
        if default_top_k <= 0:
            raise ValueError("default_top_k must be greater than zero.")
        if candidate_top_k <= 0:
            raise ValueError("candidate_top_k must be greater than zero.")
        self._retriever = retriever
        self._llm_client = llm_client
        self._default_top_k = default_top_k
        self._candidate_top_k = candidate_top_k

    def run(
        self,
        routing_decision: RoutingDecision,
        *,
        query: str | None = None,
        top_k: int | None = None,
    ) -> RiskResult:
        """
        Execute Item 1A-focused retrieval per company and return verified risks.
        """
        effective_query = (query if query is not None else routing_decision.query).strip()
        if not effective_query:
            raise ValueError("Query must not be empty.")

        validate_agent_routing_decision(
            routing_decision,
            required_agent=AgentType.RISK,
            agent_label="RiskAgent",
        )

        effective_top_k = top_k if top_k is not None else self._default_top_k
        if effective_top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        fetch_k = max(effective_top_k, self._candidate_top_k)
        fallback_non_item_1a: list[CompanyTicker] = []

        def prioritize_item_1a(
            company: CompanyTicker,
            chunks: list[EvidenceChunk],
        ) -> list[EvidenceChunk]:
            if not chunks:
                return []
            item_1a_chunks = [
                chunk for chunk in chunks if chunk.section_id == SectionID.ITEM_1A
            ]
            if item_1a_chunks:
                return item_1a_chunks[:effective_top_k]
            fallback_non_item_1a.append(company)
            return chunks[:effective_top_k]

        retrieval_start = perf_counter()
        evidence_by_company, retrieved_chunks, missing_companies = retrieve_per_company(
            self._retriever,
            query=effective_query,
            companies=routing_decision.companies,
            top_k=fetch_k,
            post_filter=prioritize_item_1a,
        )
        retrieval_ms = round((perf_counter() - retrieval_start) * 1000.0, 3)

        if not retrieved_chunks:
            return RiskResult(
                query=effective_query,
                query_type=routing_decision.query_type,
                companies=list(routing_decision.companies),
                risk_summary=(
                    "Insufficient risk-factor evidence found in the retrieved "
                    "SEC 10-K filings to answer this query."
                ),
                material_risks=[],
                evidence_by_company=evidence_by_company,
                retrieved_chunks=[],
                item_1a_chunk_count=0,
                fallback_non_item_1a_companies=fallback_non_item_1a,
                insufficient_evidence=True,
                limitations=[
                    "No relevant risk chunks were retrieved for the requested company/companies."
                ],
                missing_companies=missing_companies,
                invalid_citations_removed=[],
                ungrounded_risk_count=0,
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
            fallback_non_item_1a=fallback_non_item_1a,
            generation=generation,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )

    def _get_llm_client(self) -> RiskLLMClient:
        if self._llm_client is None:
            self._llm_client = OpenAIRiskLLM()
        return self._llm_client

    @staticmethod
    def _build_system_prompt(query_type: QueryType) -> str:
        guidance = [_RISK_SYSTEM_PROMPT.strip()]
        if query_type == QueryType.COMPARISON:
            guidance.append(
                "Query focus (Risk Comparison): Identify and compare material risks "
                "for each requested company separately using each company's own "
                "Item 1A disclosures, noting any missing company evidence explicitly."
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
        fallback_non_item_1a: list[CompanyTicker],
        generation: RiskGenerationResult,
        retrieval_ms: float,
        generation_ms: float,
    ) -> RiskResult:
        evidence_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}

        verified_risks: list[MaterialRiskItem] = []
        invalid_citations_removed: list[str] = []
        seen_invalid: set[str] = set()
        ungrounded_risk_count = 0

        for risk_draft in generation.draft.material_risks:
            cleaned_quotes = [q.strip() for q in risk_draft.supporting_quotes if q.strip()]
            primary_quote = cleaned_quotes[0] if cleaned_quotes else None

            citations, dropped = resolve_citations(
                risk_draft.cited_chunk_ids,
                evidence_by_id=evidence_by_id,
                quote=primary_quote,
            )

            for chunk_id in dropped:
                if chunk_id not in seen_invalid:
                    seen_invalid.add(chunk_id)
                    invalid_citations_removed.append(chunk_id)

            is_grounded = bool(citations)
            if not is_grounded:
                ungrounded_risk_count += 1

            verified_risks.append(
                MaterialRiskItem(
                    company_ticker=risk_draft.company_ticker.strip().upper(),
                    title=risk_draft.title,
                    category=risk_draft.category,
                    summary=risk_draft.summary,
                    disclosure_framing=risk_draft.disclosure_framing,
                    supporting_quotes=cleaned_quotes,
                    citations=citations,
                    is_grounded=is_grounded,
                    dropped_invalid_chunk_ids=dropped,
                )
            )

        limitations = list(generation.draft.limitations)
        if fallback_non_item_1a:
            limitations.append(
                "No Item 1A (Risk Factors) chunks were retrieved for: "
                + ", ".join(c.value for c in fallback_non_item_1a)
                + "; used available non-Item 1A chunks instead."
            )
        if missing_companies:
            limitations.append(
                "No evidence chunks were retrieved for: "
                + ", ".join(c.value for c in missing_companies)
                + "."
            )
        if ungrounded_risk_count > 0:
            limitations.append(
                f"{ungrounded_risk_count} material risk item(s) lacked valid retrieved chunk citations."
            )

        item_1a_chunk_count = sum(
            1 for chunk in retrieved_chunks if chunk.section_id == SectionID.ITEM_1A
        )
        insufficient_evidence = generation.draft.insufficient_evidence or bool(
            missing_companies
        )

        return RiskResult(
            query=query,
            query_type=routing_decision.query_type,
            companies=list(routing_decision.companies),
            risk_summary=generation.draft.risk_summary,
            material_risks=verified_risks,
            evidence_by_company=evidence_by_company,
            retrieved_chunks=retrieved_chunks,
            item_1a_chunk_count=item_1a_chunk_count,
            fallback_non_item_1a_companies=fallback_non_item_1a,
            insufficient_evidence=insufficient_evidence,
            limitations=limitations,
            missing_companies=missing_companies,
            invalid_citations_removed=invalid_citations_removed,
            ungrounded_risk_count=ungrounded_risk_count,
            model_name=generation.model_name,
            usage=generation.usage,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
        )
