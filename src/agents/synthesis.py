"""
Synthesis Agent for FinSight (Gate 6D).

Combines Research Agent and Risk Agent specialist outputs, handles
multi-company synthesis, resolves or explicitly reports conflicts and
inconsistencies, verifies all final citations strictly against retrieved
evidence chunks, and computes an initial source-support confidence score.
"""

from __future__ import annotations

from time import perf_counter
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.agents.common import (
    Citation,
    CitedClaim,
    EvidenceChunk,
    resolve_citations,
    validate_agent_routing_decision,
)
from src.agents.llm import (
    DEFAULT_OPENAI_MODEL,
    LLMUsage,
    OpenAIStructuredLLM,
)
from src.agents.research import ResearchResult
from src.agents.risk import RiskResult
from src.agents.router import AgentType, CompanyTicker, QueryType, RoutingDecision


DEFAULT_SYNTHESIS_MODEL = DEFAULT_OPENAI_MODEL

_SYNTHESIS_SYSTEM_PROMPT = """You are the FinSight Synthesis Agent producing the final user-facing financial intelligence response grounded in SEC 10-K filings.

Strict synthesis and citation rules:
1. Combine ONLY the verified evidence and specialist findings provided below. Do NOT introduce outside facts, assumptions, or unstated numbers.
2. Never invent, alter, or extrapolate `chunk_id` values, filing years, sections, or financial metrics.
3. Every claim in `claims` MUST cite one or more exact `chunk_id` values present in the provided retrieved evidence.
4. Preserve specific risk terminology, named regulations, concrete operational mechanisms (e.g., "lead times", "reputational", "export controls", "competitive harm"), and exact quantitative figures from the specialist findings instead of over-summarizing them into generic language.
5. For multi-company comparison queries, organize and compare findings across all requested companies clearly, and explicitly note if evidence is missing for any company.
6. If specialist outputs or filing passages contain conflicting figures, timelines, or statements, either explain the reconciliation with citations (`resolution_status="resolved"`) or report the discrepancy explicitly (`resolution_status="unresolved_inconsistency"`) in `conflicts_or_inconsistencies`.
7. Do not convert disclosed qualitative risks into invented numerical probabilities.
"""


class ConflictReport(BaseModel):
    """Resolved conflict or reported inconsistency surfaced during synthesis."""

    model_config = ConfigDict(frozen=True)

    topic: str
    description: str
    affected_companies: list[str] = Field(default_factory=list)
    resolution_status: Literal["resolved", "unresolved_inconsistency"]
    citations: list[Citation] = Field(default_factory=list)
    dropped_invalid_chunk_ids: list[str] = Field(default_factory=list)


class ConfidenceBreakdown(BaseModel):
    """Transparent breakdown of the initial source-support confidence score."""

    model_config = ConfigDict(frozen=True)

    citation_accuracy: float
    retrieval_relevance: float
    hallucination_rate: float
    confidence: float
    basis_note: str = (
        "Initial source-support heuristic (not a calibrated statistical probability)."
    )


class LLMSynthesisConflictDraft(BaseModel):
    """Raw conflict entry emitted by the LLM before citation verification."""

    model_config = ConfigDict(frozen=True)

    topic: str
    description: str
    affected_companies: list[str] = Field(default_factory=list)
    resolution_status: Literal["resolved", "unresolved_inconsistency"] = (
        "unresolved_inconsistency"
    )
    cited_chunk_ids: list[str] = Field(default_factory=list)


class LLMSynthesisClaimDraft(BaseModel):
    """Raw synthesis claim emitted by the LLM before citation verification."""

    model_config = ConfigDict(frozen=True)

    statement: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    supporting_quote: str | None = None


class LLMSynthesisDraft(BaseModel):
    """Structured synthesis output emitted by the LLM."""

    model_config = ConfigDict(frozen=True)

    final_answer: str
    claims: list[LLMSynthesisClaimDraft] = Field(default_factory=list)
    conflicts_or_inconsistencies: list[LLMSynthesisConflictDraft] = Field(
        default_factory=list
    )
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)


class SynthesisGenerationResult(BaseModel):
    """Wrapper combining a parsed LLM synthesis draft with model and usage metadata."""

    model_config = ConfigDict(frozen=True)

    draft: LLMSynthesisDraft
    model_name: str
    usage: LLMUsage = Field(default_factory=LLMUsage)


class SynthesisResult(BaseModel):
    """Final verified response produced by the FinSight Synthesis Agent."""

    model_config = ConfigDict(frozen=True)

    query: str
    query_type: QueryType
    companies: list[CompanyTicker]
    final_answer: str
    claims: list[CitedClaim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    conflicts_or_inconsistencies: list[ConflictReport] = Field(default_factory=list)
    confidence_score: float
    confidence_breakdown: ConfidenceBreakdown
    insufficient_evidence: bool = False
    limitations: list[str] = Field(default_factory=list)
    missing_companies: list[CompanyTicker] = Field(default_factory=list)
    invalid_citations_removed: list[str] = Field(default_factory=list)
    ungrounded_claim_count: int = 0
    model_name: str
    usage: LLMUsage = Field(default_factory=LLMUsage)
    generation_ms: float = 0.0


class SynthesisLLMClient(Protocol):
    """Minimal structured generation interface required by SynthesisAgent."""

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> SynthesisGenerationResult: ...


class OpenAISynthesisLLM(OpenAIStructuredLLM):
    """
    OpenAI-compatible structured-output generator for SynthesisAgent.

    Inherits multi-provider env resolution and `json_object` fallback from
    OpenAIStructuredLLM.
    """

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> SynthesisGenerationResult:
        draft, model_name, usage = self.generate_structured(
            schema=LLMSynthesisDraft,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return SynthesisGenerationResult(
            draft=draft,
            model_name=model_name,
            usage=usage,
        )


class SynthesisAgent:
    """
    Combines specialist agent outputs into a final cited answer with conflict
    reporting and an initial source-support confidence score.
    """

    def __init__(self, llm_client: SynthesisLLMClient | None = None) -> None:
        self._llm_client = llm_client

    def run(
        self,
        routing_decision: RoutingDecision,
        *,
        research_result: ResearchResult | None = None,
        risk_result: RiskResult | None = None,
        query: str | None = None,
    ) -> SynthesisResult:
        """Synthesize specialist outputs into a final cited answer."""
        effective_query = (query if query is not None else routing_decision.query).strip()
        if not effective_query:
            raise ValueError("Query must not be empty.")

        self._validate_inputs(
            routing_decision=routing_decision,
            research_result=research_result,
            risk_result=risk_result,
        )

        evidence_by_id = self._collect_evidence_index(
            research_result=research_result,
            risk_result=risk_result,
        )
        missing_companies = self._collect_missing_companies(
            routing_decision=routing_decision,
            evidence_by_id=evidence_by_id,
        )

        if not evidence_by_id:
            zero_confidence = ConfidenceBreakdown(
                citation_accuracy=0.0,
                retrieval_relevance=0.0,
                hallucination_rate=0.0,
                confidence=0.0,
            )
            return SynthesisResult(
                query=effective_query,
                query_type=routing_decision.query_type,
                companies=list(routing_decision.companies),
                final_answer=(
                    "Insufficient evidence found in the retrieved SEC 10-K filings "
                    "to answer this query."
                ),
                claims=[],
                citations=[],
                conflicts_or_inconsistencies=[],
                confidence_score=0.0,
                confidence_breakdown=zero_confidence,
                insufficient_evidence=True,
                limitations=self._merge_limitations(
                    base_limitations=[
                        "No retrieved 10-K evidence chunks were available for synthesis."
                    ],
                    research_result=research_result,
                    risk_result=risk_result,
                    missing_companies=missing_companies,
                    ungrounded_claim_count=0,
                ),
                missing_companies=missing_companies,
                invalid_citations_removed=[],
                ungrounded_claim_count=0,
                model_name="none",
                usage=LLMUsage(),
            )

        llm_client = self._get_llm_client()
        system_prompt = self._build_system_prompt(routing_decision.query_type)
        user_prompt = self._build_user_prompt(
            query=effective_query,
            routing_decision=routing_decision,
            research_result=research_result,
            risk_result=risk_result,
            evidence_by_id=evidence_by_id,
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
            research_result=research_result,
            risk_result=risk_result,
            evidence_by_id=evidence_by_id,
            missing_companies=missing_companies,
            generation=generation,
            generation_ms=generation_ms,
        )

    def _get_llm_client(self) -> SynthesisLLMClient:
        if self._llm_client is None:
            self._llm_client = OpenAISynthesisLLM()
        return self._llm_client

    @staticmethod
    def _validate_inputs(
        *,
        routing_decision: RoutingDecision,
        research_result: ResearchResult | None,
        risk_result: RiskResult | None,
    ) -> None:
        validate_agent_routing_decision(
            routing_decision,
            required_agent=AgentType.SYNTHESIS,
            agent_label="SynthesisAgent",
        )

        if research_result is None and risk_result is None:
            raise ValueError(
                "SynthesisAgent requires at least one specialist result "
                "(research_result or risk_result)."
            )
        if AgentType.RESEARCH in routing_decision.agents and research_result is None:
            raise ValueError(
                "RoutingDecision assigns ResearchAgent, so research_result is required."
            )
        if AgentType.RISK in routing_decision.agents and risk_result is None:
            raise ValueError(
                "RoutingDecision assigns RiskAgent, so risk_result is required."
            )

    @staticmethod
    def _collect_evidence_index(
        *,
        research_result: ResearchResult | None,
        risk_result: RiskResult | None,
    ) -> dict[str, EvidenceChunk]:
        evidence_by_id: dict[str, EvidenceChunk] = {}
        for specialist in (research_result, risk_result):
            if specialist is None:
                continue
            for chunk in specialist.retrieved_chunks:
                if chunk.chunk_id not in evidence_by_id:
                    evidence_by_id[chunk.chunk_id] = chunk
        return evidence_by_id

    @staticmethod
    def _collect_missing_companies(
        *,
        routing_decision: RoutingDecision,
        evidence_by_id: dict[str, EvidenceChunk],
    ) -> list[CompanyTicker]:
        covered = {chunk.company_ticker for chunk in evidence_by_id.values()}
        return [
            company
            for company in routing_decision.companies
            if company.value not in covered
        ]

    @staticmethod
    def _build_system_prompt(query_type: QueryType) -> str:
        guidance = [_SYNTHESIS_SYSTEM_PROMPT.strip()]
        if query_type == QueryType.COMPARISON:
            guidance.append(
                "Synthesis focus (Multi-Company Comparison): Structure the final "
                "answer to compare every requested company clearly, highlighting key "
                "similarities, differences, and any gaps where a company lacked evidence."
            )
        elif query_type == QueryType.SENTIMENT:
            guidance.append(
                "Synthesis focus (Sentiment / Outlook): Summarize management tone, "
                "outlook, headwinds, and tailwinds strictly as supported by the "
                "cited 10-K passages."
            )
        elif query_type == QueryType.RISK:
            guidance.append(
                "Synthesis focus (Risk Analysis): Consolidate material risks with "
                "qualitative disclosure framing and exact supporting citations."
            )
        return "\n\n".join(guidance)

    @staticmethod
    def _collect_cited_chunk_ids(
        *,
        research_result: ResearchResult | None,
        risk_result: RiskResult | None,
    ) -> set[str]:
        cited_ids: set[str] = set()
        if research_result is not None:
            for claim in research_result.claims:
                if claim.is_grounded:
                    cited_ids.update(cit.chunk_id for cit in claim.citations)
        if risk_result is not None:
            for risk in risk_result.material_risks:
                if risk.is_grounded:
                    cited_ids.update(cit.chunk_id for cit in risk.citations)
        return cited_ids

    @staticmethod
    def _select_prompt_chunks(
        *,
        research_result: ResearchResult | None,
        risk_result: RiskResult | None,
        evidence_by_id: dict[str, EvidenceChunk],
    ) -> list[EvidenceChunk]:
        cited_ids = SynthesisAgent._collect_cited_chunk_ids(
            research_result=research_result,
            risk_result=risk_result,
        )
        if cited_ids:
            return [
                chunk
                for chunk_id, chunk in evidence_by_id.items()
                if chunk_id in cited_ids
            ]

        # Fallback only when specialists returned zero grounded citations:
        # keep at most 2 highest-ranked chunks per company to stay compact.
        per_company_count: dict[str, int] = {}
        fallback: list[EvidenceChunk] = []
        for chunk in evidence_by_id.values():
            count = per_company_count.get(chunk.company_ticker, 0)
            if count >= 2:
                continue
            per_company_count[chunk.company_ticker] = count + 1
            fallback.append(chunk)
        return fallback

    @staticmethod
    def _build_user_prompt(
        *,
        query: str,
        routing_decision: RoutingDecision,
        research_result: ResearchResult | None,
        risk_result: RiskResult | None,
        evidence_by_id: dict[str, EvidenceChunk],
    ) -> str:
        lines: list[str] = [
            f"User Query: {query}",
            f"Query Type: {routing_decision.query_type.value}",
            "Target Companies: "
            + ", ".join(company.value for company in routing_decision.companies),
        ]

        if research_result is not None:
            lines.extend(
                [
                    "",
                    "=== Research Agent Findings ===",
                    f"Draft Answer: {research_result.draft_answer}",
                    "Grounded Claims:",
                ]
            )
            grounded_claims = [c for c in research_result.claims if c.is_grounded]
            if not grounded_claims:
                lines.append("  (None)")
            for claim in grounded_claims:
                cids = ", ".join(cit.chunk_id for cit in claim.citations)
                lines.append(f"  - {claim.statement} [citations: {cids}]")
            if research_result.limitations:
                lines.append(
                    "Research Limitations: " + "; ".join(research_result.limitations)
                )

        if risk_result is not None:
            lines.extend(
                [
                    "",
                    "=== Risk Agent Findings ===",
                    f"Risk Summary: {risk_result.risk_summary}",
                    "Grounded Material Risks:",
                ]
            )
            grounded_risks = [r for r in risk_result.material_risks if r.is_grounded]
            if not grounded_risks:
                lines.append("  (None)")
            for risk in grounded_risks:
                cids = ", ".join(cit.chunk_id for cit in risk.citations)
                lines.append(
                    f"  - [{risk.company_ticker}] {risk.title} ({risk.category.value}): "
                    f"{risk.summary} | Framing: {risk.disclosure_framing} "
                    f"[citations: {cids}]"
                )
            if risk_result.limitations:
                lines.append("Risk Limitations: " + "; ".join(risk_result.limitations))

        prompt_chunks = SynthesisAgent._select_prompt_chunks(
            research_result=research_result,
            risk_result=risk_result,
            evidence_by_id=evidence_by_id,
        )
        lines.extend(["", "=== Cited Evidence Chunks ==="])
        for chunk in prompt_chunks:
            compact_text = " ".join(chunk.text.split())
            lines.append(f"[{chunk.chunk_id} | {chunk.section_name}]")
            lines.append(compact_text)

        return "\n".join(lines).strip()

    @classmethod
    def _verify_and_assemble(
        cls,
        *,
        query: str,
        routing_decision: RoutingDecision,
        research_result: ResearchResult | None,
        risk_result: RiskResult | None,
        evidence_by_id: dict[str, EvidenceChunk],
        missing_companies: list[CompanyTicker],
        generation: SynthesisGenerationResult,
        generation_ms: float,
    ) -> SynthesisResult:
        verified_claims: list[CitedClaim] = []
        invalid_citations_removed: list[str] = []
        seen_invalid: set[str] = set()
        ungrounded_claim_count = 0

        def record_invalid(ids: list[str]) -> None:
            for chunk_id in ids:
                if chunk_id not in seen_invalid:
                    seen_invalid.add(chunk_id)
                    invalid_citations_removed.append(chunk_id)

        for claim_draft in generation.draft.claims:
            citations, dropped = resolve_citations(
                claim_draft.cited_chunk_ids,
                evidence_by_id=evidence_by_id,
                quote=claim_draft.supporting_quote,
            )
            record_invalid(dropped)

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

        verified_conflicts: list[ConflictReport] = []
        for conflict_draft in generation.draft.conflicts_or_inconsistencies:
            conflict_citations, dropped = resolve_citations(
                conflict_draft.cited_chunk_ids,
                evidence_by_id=evidence_by_id,
            )
            record_invalid(dropped)
            verified_conflicts.append(
                ConflictReport(
                    topic=conflict_draft.topic,
                    description=conflict_draft.description,
                    affected_companies=[
                        c.strip().upper()
                        for c in conflict_draft.affected_companies
                        if c.strip()
                    ],
                    resolution_status=conflict_draft.resolution_status,
                    citations=conflict_citations,
                    dropped_invalid_chunk_ids=dropped,
                )
            )

        all_citations = cls._deduplicate_citations(verified_claims, verified_conflicts)

        confidence_breakdown = cls._compute_confidence(
            routing_decision=routing_decision,
            verified_claims=verified_claims,
            evidence_by_id=evidence_by_id,
            missing_companies=missing_companies,
        )

        limitations = cls._merge_limitations(
            base_limitations=list(generation.draft.limitations),
            research_result=research_result,
            risk_result=risk_result,
            missing_companies=missing_companies,
            ungrounded_claim_count=ungrounded_claim_count,
        )

        insufficient_evidence = (
            generation.draft.insufficient_evidence
            or bool(missing_companies)
            or (
                (research_result is not None and research_result.insufficient_evidence)
                and (risk_result is None or risk_result.insufficient_evidence)
            )
        )

        return SynthesisResult(
            query=query,
            query_type=routing_decision.query_type,
            companies=list(routing_decision.companies),
            final_answer=generation.draft.final_answer,
            claims=verified_claims,
            citations=all_citations,
            conflicts_or_inconsistencies=verified_conflicts,
            confidence_score=confidence_breakdown.confidence,
            confidence_breakdown=confidence_breakdown,
            insufficient_evidence=insufficient_evidence,
            limitations=limitations,
            missing_companies=missing_companies,
            invalid_citations_removed=invalid_citations_removed,
            ungrounded_claim_count=ungrounded_claim_count,
            model_name=generation.model_name,
            usage=generation.usage,
            generation_ms=generation_ms,
        )

    @staticmethod
    def _deduplicate_citations(
        claims: list[CitedClaim],
        conflicts: list[ConflictReport],
    ) -> list[Citation]:
        unique: list[Citation] = []
        seen_ids: set[str] = set()
        for source_list in [
            *[claim.citations for claim in claims],
            *[conflict.citations for conflict in conflicts],
        ]:
            for citation in source_list:
                if citation.chunk_id not in seen_ids:
                    seen_ids.add(citation.chunk_id)
                    unique.append(citation)
        return unique

    @staticmethod
    def _compute_confidence(
        *,
        routing_decision: RoutingDecision,
        verified_claims: list[CitedClaim],
        evidence_by_id: dict[str, EvidenceChunk],
        missing_companies: list[CompanyTicker],
    ) -> ConfidenceBreakdown:
        """
        Compute initial confidence using the Gate 6D / Section 10 formula:
            confidence = citation_accuracy * 0.4
                       + retrieval_relevance * 0.4
                       + (1 - hallucination_rate) * 0.2
        """
        total_claims = len(verified_claims)
        grounded_claims = sum(1 for claim in verified_claims if claim.is_grounded)

        if total_claims == 0 or grounded_claims == 0 or not evidence_by_id:
            return ConfidenceBreakdown(
                citation_accuracy=0.0,
                retrieval_relevance=0.0,
                hallucination_rate=1.0 if total_claims > 0 else 0.0,
                confidence=0.0,
            )

        valid_refs = sum(len(claim.citations) for claim in verified_claims)
        dropped_refs = sum(
            len(claim.dropped_invalid_chunk_ids) for claim in verified_claims
        )
        total_refs = valid_refs + dropped_refs

        grounded_ratio = grounded_claims / total_claims
        valid_ref_ratio = (valid_refs / total_refs) if total_refs > 0 else 0.0
        citation_accuracy = round(grounded_ratio * valid_ref_ratio, 4)

        cited_chunk_ids = {
            citation.chunk_id
            for claim in verified_claims
            for citation in claim.citations
        }
        relevant_chunks = [
            evidence_by_id[cid] for cid in cited_chunk_ids if cid in evidence_by_id
        ]
        if not relevant_chunks:
            relevant_chunks = list(evidence_by_id.values())

        avg_similarity = sum(
            max(0.0, min(1.0, chunk.dense_similarity_score))
            for chunk in relevant_chunks
        ) / len(relevant_chunks)

        total_companies = len(routing_decision.companies)
        covered_companies = max(0, total_companies - len(missing_companies))
        coverage_factor = (
            covered_companies / total_companies if total_companies > 0 else 0.0
        )
        retrieval_relevance = round(avg_similarity * coverage_factor, 4)

        ungrounded_or_invalid_claims = sum(
            1
            for claim in verified_claims
            if (not claim.is_grounded) or bool(claim.dropped_invalid_chunk_ids)
        )
        hallucination_rate = round(ungrounded_or_invalid_claims / total_claims, 4)

        raw_confidence = (
            citation_accuracy * 0.4
            + retrieval_relevance * 0.4
            + (1.0 - hallucination_rate) * 0.2
        )
        confidence = round(max(0.0, min(1.0, raw_confidence)), 4)

        return ConfidenceBreakdown(
            citation_accuracy=citation_accuracy,
            retrieval_relevance=retrieval_relevance,
            hallucination_rate=hallucination_rate,
            confidence=confidence,
        )

    @staticmethod
    def _merge_limitations(
        *,
        base_limitations: list[str],
        research_result: ResearchResult | None,
        risk_result: RiskResult | None,
        missing_companies: list[CompanyTicker],
        ungrounded_claim_count: int,
    ) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()

        def add_unique(items: list[str]) -> None:
            for item in items:
                clean = item.strip()
                if clean and clean not in seen:
                    seen.add(clean)
                    merged.append(clean)

        add_unique(base_limitations)
        if research_result is not None:
            add_unique(research_result.limitations)
        if risk_result is not None:
            add_unique(risk_result.limitations)

        if missing_companies:
            add_unique(
                [
                    "No evidence chunks were retrieved for: "
                    + ", ".join(c.value for c in missing_companies)
                    + "."
                ]
            )
        if ungrounded_claim_count > 0:
            add_unique(
                [
                    f"{ungrounded_claim_count} synthesized claim(s) lacked valid "
                    "retrieved chunk citations."
                ]
            )

        return merged
