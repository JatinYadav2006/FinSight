"""
Post-hoc evaluation layer for FinSight (Gate 7).

Evaluates synthesized answers against retrieved SEC 10-K evidence:
- Claim-level hallucination checks tracked separately for:
    * numerical claims
    * qualitative claims
    * cross-company claims
- Citation-level support accuracy
- Initial confidence score calculation (Section 10 specification)
- Latency, token, and approximate cost tracking
- Non-blocking background evaluation helper (`evaluate_async`)
"""

from __future__ import annotations

import re
from concurrent.futures import Future, ThreadPoolExecutor
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.agents.common import CitedClaim, EvidenceChunk
from src.agents.llm import LLMUsage, OpenAIStructuredLLM
from src.agents.pipeline import PipelineResult, PipelineTiming
from src.agents.router import CompanyTicker, QueryType, Router
from src.agents.synthesis import ConfidenceBreakdown, SynthesisResult


_WHITESPACE_PATTERN = re.compile(r"\s+")
_FILING_CODE_PATTERN = re.compile(r"\b10-[KQ]\b", re.IGNORECASE)
_STANDALONE_YEAR_PATTERN = re.compile(r"\b(?:19|20)\d{2}\b")
_PAREN_NEGATIVE_PATTERN = re.compile(
    r"(?:[$€£]\s*)?\(\s*(?:[$€£]\s*)?(\d[\d,]*(?:\.\d+)?)\s*\)"
)
_CURRENCY_SPACE_PATTERN = re.compile(r"([$€£])\s+(\d)")
_PERCENT_SPACE_PATTERN = re.compile(r"(\d)\s+%")
_MINUS_CURRENCY_PATTERN = re.compile(r"-\s*[$€£]\s*(\d)")
_COMMA_NUMBER_PATTERN = re.compile(r"(\d),(\d{3})(?!\d)")
_NUMERIC_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:-?(?:[$€£]\s*)?\d[\d,]*(?:\.\d+)?%?|"
    r"(?:[$€£]\s*)?\(\s*(?:[$€£]\s*)?\d[\d,]*(?:\.\d+)?\s*\))"
)
_WORD_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

_STOPWORDS: set[str] = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "by",
    "with",
    "from",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "has",
    "have",
    "had",
    "its",
    "their",
    "that",
    "this",
    "these",
    "those",
    "which",
    "while",
    "such",
    "into",
    "over",
    "under",
    "across",
    "between",
    "than",
    "also",
    "may",
    "could",
    "would",
    "can",
    "will",
    "reported",
    "disclosed",
    "discloses",
    "company",
    "fiscal",
    "year",
}

# Approximate USD per 1M tokens (input, output). Free-tier providers default to $0.00.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.0, 0.0),
    "llama-3.3-70b-versatile": (0.0, 0.0),
}


class ClaimSupportStatus(StrEnum):
    """Support verdict for an individual factual claim."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    NEEDS_MANUAL_REVIEW = "needs_manual_review"


class CategoryMetrics(BaseModel):
    """Support and hallucination counts for a single claim category."""

    model_config = ConfigDict(frozen=True)

    total: int = 0
    supported: int = 0
    unsupported: int = 0
    manual_review_count: int = 0
    hallucination_rate: float = 0.0


class HallucinationBreakdown(BaseModel):
    """Hallucination tracking broken down by claim type."""

    model_config = ConfigDict(frozen=True)

    numerical: CategoryMetrics
    qualitative: CategoryMetrics
    cross_company: CategoryMetrics
    overall: CategoryMetrics


class CitationEvaluation(BaseModel):
    """Verification outcome for one citation attached to a claim."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    is_supported: bool
    needs_manual_review: bool = False
    quote_verified: bool | None = None
    overlap_score: float = 0.0
    reason: str


class ClaimEvaluation(BaseModel):
    """Verification outcome for one factual claim."""

    model_config = ConfigDict(frozen=True)

    statement: str
    is_numerical: bool
    is_cross_company: bool
    status: ClaimSupportStatus
    missing_numbers: list[str] = Field(default_factory=list)
    citation_evaluations: list[CitationEvaluation] = Field(default_factory=list)
    reason: str


class PerformanceMetrics(BaseModel):
    """Latency, token usage, and approximate query cost telemetry."""

    model_config = ConfigDict(frozen=True)

    total_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    approximate_cost_usd: float = 0.0
    model_name: str = "none"
    pricing_note: str = ""


class EvaluationReport(BaseModel):
    """Complete evaluation report for a FinSight answer."""

    model_config = ConfigDict(frozen=True)

    query: str
    query_type: QueryType
    companies: list[CompanyTicker]
    hallucination_breakdown: HallucinationBreakdown
    overall_hallucination_rate: float
    citation_accuracy: float
    retrieval_relevance: float
    confidence_score: float
    confidence_breakdown: ConfidenceBreakdown
    claim_evaluations: list[ClaimEvaluation] = Field(default_factory=list)
    performance: PerformanceMetrics
    evaluation_method: Literal["deterministic", "hybrid_llm_judge"] = "deterministic"


class LLMClaimVerdict(BaseModel):
    """Optional LLM-judge verdict for a single claim."""

    model_config = ConfigDict(frozen=True)

    claim_index: int
    supported: bool
    reason: str


class LLMEvaluationJudgment(BaseModel):
    """Structured batch entailment judgment from an optional LLM judge."""

    model_config = ConfigDict(frozen=True)

    verdicts: list[LLMClaimVerdict] = Field(default_factory=list)


class EvaluationLLMClient(Protocol):
    """Optional semantic entailment judge interface."""

    def judge(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMEvaluationJudgment: ...


class OpenAIEvaluationLLM(OpenAIStructuredLLM):
    """Optional OpenAI-compatible LLM judge for claim entailment verification."""

    def judge(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMEvaluationJudgment:
        judgment, _, _ = self.generate_structured(
            schema=LLMEvaluationJudgment,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
        return judgment


class AnswerEvaluator:
    """
    Evaluates synthesized FinSight answers for hallucination rate, citation
    accuracy, confidence calibration, and performance/cost telemetry.

    Runs deterministically by default (zero LLM calls) and optionally accepts
    an `EvaluationLLMClient` for semantic entailment checks.
    """

    def __init__(
        self,
        *,
        llm_judge: EvaluationLLMClient | None = None,
        min_lexical_overlap: float = 0.25,
        max_workers: int = 2,
    ) -> None:
        if not 0.0 <= min_lexical_overlap <= 1.0:
            raise ValueError("min_lexical_overlap must be between 0.0 and 1.0.")
        self._llm_judge = llm_judge
        self._min_lexical_overlap = min_lexical_overlap
        self._max_workers = max_workers
        self._executor: ThreadPoolExecutor | None = None

    def close(self) -> None:
        """Shut down the background evaluation executor if it was started."""
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def evaluate(self, pipeline_result: PipelineResult) -> EvaluationReport:
        """Evaluate a completed FinSightPipeline result."""
        if pipeline_result.status != "completed" or pipeline_result.synthesis_result is None:
            raise ValueError(
                "Cannot evaluate a PipelineResult without a completed synthesis_result."
            )

        evidence_by_id: dict[str, EvidenceChunk] = {}
        for specialist in (
            pipeline_result.research_result,
            pipeline_result.risk_result,
        ):
            if specialist is None:
                continue
            for chunk in specialist.retrieved_chunks:
                if chunk.chunk_id not in evidence_by_id:
                    evidence_by_id[chunk.chunk_id] = chunk

        return self.evaluate_synthesis(
            pipeline_result.synthesis_result,
            evidence_by_id=evidence_by_id,
            timing=pipeline_result.timing,
            total_usage=pipeline_result.total_usage,
        )

    def evaluate_async(self, pipeline_result: PipelineResult) -> Future[EvaluationReport]:
        """Schedule evaluation asynchronously so it never blocks user responses."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix="finsight-eval",
            )
        return self._executor.submit(self.evaluate, pipeline_result)

    def evaluate_synthesis(
        self,
        synthesis_result: SynthesisResult,
        *,
        evidence_by_id: dict[str, EvidenceChunk] | None = None,
        timing: PipelineTiming | None = None,
        total_usage: LLMUsage | None = None,
    ) -> EvaluationReport:
        """Evaluate a SynthesisResult directly against retrieved evidence chunks."""
        evidence_map = evidence_by_id or {}

        judge_verdicts: dict[int, LLMClaimVerdict] = {}
        evaluation_method: Literal["deterministic", "hybrid_llm_judge"] = "deterministic"

        if self._llm_judge is not None and synthesis_result.claims and evidence_map:
            evaluation_method = "hybrid_llm_judge"
            judge_verdicts = self._run_llm_judge(
                claims=synthesis_result.claims,
                evidence_by_id=evidence_map,
            )

        claim_evaluations: list[ClaimEvaluation] = []
        total_citation_checks = 0
        supported_citation_checks = 0

        for idx, claim in enumerate(synthesis_result.claims):
            is_numerical = _is_numerical_claim(claim.statement)
            is_cross_company = _is_cross_company_claim(claim)

            citation_evals, claim_missing_numbers, claim_status, reason = (
                self._evaluate_claim(
                    claim=claim,
                    evidence_by_id=evidence_map,
                    judge_verdict=judge_verdicts.get(idx),
                )
            )

            total_citation_checks += len(citation_evals) + len(
                claim.dropped_invalid_chunk_ids
            )
            supported_citation_checks += sum(
                1 for item in citation_evals if item.is_supported
            )

            claim_evaluations.append(
                ClaimEvaluation(
                    statement=claim.statement,
                    is_numerical=is_numerical,
                    is_cross_company=is_cross_company,
                    status=claim_status,
                    missing_numbers=claim_missing_numbers,
                    citation_evaluations=citation_evals,
                    reason=reason,
                )
            )

        breakdown = _build_hallucination_breakdown(claim_evaluations)

        citation_accuracy = (
            round(supported_citation_checks / total_citation_checks, 4)
            if total_citation_checks > 0
            else 0.0
        )

        retrieval_relevance = _compute_retrieval_relevance(
            synthesis_result=synthesis_result,
            evidence_by_id=evidence_map,
        )

        if not claim_evaluations:
            confidence_score = 0.0
        else:
            raw_conf = (
                citation_accuracy * 0.4
                + retrieval_relevance * 0.4
                + (1.0 - breakdown.overall.hallucination_rate) * 0.2
            )
            confidence_score = round(max(0.0, min(1.0, raw_conf)), 4)

        confidence_breakdown = ConfidenceBreakdown(
            citation_accuracy=citation_accuracy,
            retrieval_relevance=retrieval_relevance,
            hallucination_rate=breakdown.overall.hallucination_rate,
            confidence=confidence_score,
        )

        effective_usage = total_usage or synthesis_result.usage
        performance = _build_performance_metrics(
            model_name=synthesis_result.model_name,
            usage=effective_usage,
            timing=timing,
            fallback_generation_ms=synthesis_result.generation_ms,
        )

        return EvaluationReport(
            query=synthesis_result.query,
            query_type=synthesis_result.query_type,
            companies=list(synthesis_result.companies),
            hallucination_breakdown=breakdown,
            overall_hallucination_rate=breakdown.overall.hallucination_rate,
            citation_accuracy=citation_accuracy,
            retrieval_relevance=retrieval_relevance,
            confidence_score=confidence_score,
            confidence_breakdown=confidence_breakdown,
            claim_evaluations=claim_evaluations,
            performance=performance,
            evaluation_method=evaluation_method,
        )

    def _evaluate_claim(
        self,
        *,
        claim: CitedClaim,
        evidence_by_id: dict[str, EvidenceChunk],
        judge_verdict: LLMClaimVerdict | None,
    ) -> tuple[list[CitationEvaluation], list[str], ClaimSupportStatus, str]:
        if not claim.is_grounded or not claim.citations:
            return (
                [],
                _extract_metric_numbers(claim.statement),
                ClaimSupportStatus.UNSUPPORTED,
                "Claim has no valid retrieved chunk citations.",
            )

        claim_numbers = _extract_metric_numbers(claim.statement)
        claim_words = _content_tokens(claim.statement)

        citation_evals: list[CitationEvaluation] = []
        combined_cited_text_parts: list[str] = []

        for citation in claim.citations:
            source = evidence_by_id.get(citation.chunk_id)
            if source is None:
                citation_evals.append(
                    CitationEvaluation(
                        chunk_id=citation.chunk_id,
                        is_supported=False,
                        needs_manual_review=False,
                        quote_verified=False if citation.quote else None,
                        overlap_score=0.0,
                        reason="Cited chunk_id not found in retrieved evidence.",
                    )
                )
                continue

            combined_cited_text_parts.append(source.text)
            quote_verified: bool | None = None
            if citation.quote:
                quote_verified = _normalize_quote_text(
                    citation.quote
                ) in _normalize_quote_text(source.text)

            chunk_words = _content_tokens(source.text)
            overlap_score = (
                round(len(claim_words & chunk_words) / len(claim_words), 4)
                if claim_words
                else 1.0
            )

            missing_in_chunk = [
                num
                for num in claim_numbers
                if not _number_present_in_text(num, source.text)
            ]

            needs_manual_review = False
            if quote_verified is False:
                citation_supported = False
                cit_reason = "Supporting quote not found verbatim in cited chunk."
            elif claim_numbers and len(missing_in_chunk) == len(claim_numbers):
                citation_supported = False
                cit_reason = "Cited chunk lacks the numeric figures stated in the claim."
            elif overlap_score < self._min_lexical_overlap and len(claim_words) >= 3:
                # Do NOT auto-mark low-overlap paraphrases as supported; flag
                # for manual review rather than lowering min_lexical_overlap.
                citation_supported = False
                needs_manual_review = True
                cit_reason = (
                    f"Low lexical overlap ({overlap_score:.2f}); "
                    "flagged for manual review (possible valid paraphrase)."
                )
            else:
                citation_supported = True
                cit_reason = "Cited chunk supports claim content."

            citation_evals.append(
                CitationEvaluation(
                    chunk_id=citation.chunk_id,
                    is_supported=citation_supported,
                    needs_manual_review=needs_manual_review,
                    quote_verified=quote_verified,
                    overlap_score=overlap_score,
                    reason=cit_reason,
                )
            )

        combined_text = " ".join(combined_cited_text_parts)
        missing_numbers = [
            num
            for num in claim_numbers
            if not _number_present_in_text(num, combined_text)
        ]

        any_citation_supported = any(c.is_supported for c in citation_evals)
        any_manual_review = any(c.needs_manual_review for c in citation_evals)
        numbers_supported = len(missing_numbers) == 0

        if not numbers_supported:
            return (
                citation_evals,
                missing_numbers,
                ClaimSupportStatus.UNSUPPORTED,
                "Numeric figure(s) missing from cited chunks: "
                + ", ".join(missing_numbers),
            )

        if not any_citation_supported:
            if any_manual_review:
                return (
                    citation_evals,
                    [],
                    ClaimSupportStatus.NEEDS_MANUAL_REVIEW,
                    "Deterministic overlap below threshold; flagged for manual review.",
                )
            return (
                citation_evals,
                missing_numbers,
                ClaimSupportStatus.UNSUPPORTED,
                "No attached citation sufficiently supports the claim.",
            )

        if judge_verdict is not None and not judge_verdict.supported:
            return (
                citation_evals,
                missing_numbers,
                ClaimSupportStatus.UNSUPPORTED,
                f"LLM judge flagged claim as unsupported: {judge_verdict.reason}",
            )

        return (
            citation_evals,
            [],
            ClaimSupportStatus.SUPPORTED,
            "Claim supported by verified citations and evidence text.",
        )

    def _run_llm_judge(
        self,
        *,
        claims: list[CitedClaim],
        evidence_by_id: dict[str, EvidenceChunk],
    ) -> dict[int, LLMClaimVerdict]:
        assert self._llm_judge is not None
        lines = ["Verify whether each claim is strictly entailed by its cited chunks:"]
        for idx, claim in enumerate(claims):
            lines.append(f"\nClaim {idx}: {claim.statement}")
            for citation in claim.citations:
                chunk = evidence_by_id.get(citation.chunk_id)
                if chunk is not None:
                    lines.append(f"  [{chunk.chunk_id}] {chunk.text}")

        judgment = self._llm_judge.judge(
            system_prompt=(
                "You are a strict SEC filing fact-checker. Mark `supported=true` "
                "only if the cited chunks explicitly support every factual detail "
                "in the claim."
            ),
            user_prompt="\n".join(lines),
        )
        return {verdict.claim_index: verdict for verdict in judgment.verdicts}


def _normalize_ws(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", text.lower()).strip()


def _normalize_financial_formatting(text: str) -> str:
    """
    Normalize typographic and financial formatting without altering meaning:
    - curly quotes / non-breaking spaces / dashes
    - parenthetical negatives: $(7,515) / (7,515) -> -7515
    - minus + currency spacing: -$7,515 -> -7515
    - spaces after currency symbols ($ 139,404 -> $139,404) and before % (32 % -> 32%)
    - thousands commas inside numbers
    """
    out = (
        text.lower()
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2011", "-")
        .replace("\u2013", "-")
        .replace("\u00a0", " ")
    )
    out = _PAREN_NEGATIVE_PATTERN.sub(lambda m: f"-{m.group(1)}", out)
    out = _MINUS_CURRENCY_PATTERN.sub(lambda m: f"-{m.group(1)}", out)
    out = _CURRENCY_SPACE_PATTERN.sub(lambda m: f"{m.group(1)}{m.group(2)}", out)
    out = _PERCENT_SPACE_PATTERN.sub(lambda m: f"{m.group(1)}%", out)
    while _COMMA_NUMBER_PATTERN.search(out):
        out = _COMMA_NUMBER_PATTERN.sub(r"\1\2", out)
    return _WHITESPACE_PATTERN.sub(" ", out).strip()


def _normalize_quote_text(text: str) -> str:
    return _normalize_financial_formatting(text)


def _strip_identifiers_for_numeric_check(text: str) -> str:
    without_forms = _FILING_CODE_PATTERN.sub(" ", text)
    return _STANDALONE_YEAR_PATTERN.sub(" ", without_forms)


def _canonical_number_str(raw: str) -> str:
    token = raw.strip()
    is_paren_negative = token.startswith("(") and token.endswith(")")
    if is_paren_negative:
        token = token[1:-1].strip()
    token = token.replace(" ", "").rstrip("%").replace(",", "")
    for sym in ("$", "€", "£"):
        token = token.replace(sym, "")
    if is_paren_negative and not token.startswith("-"):
        token = f"-{token}"
    if not token or token == "-":
        return ""
    try:
        value = float(token)
        if value == 0.0:
            return "0"
        if value.is_integer():
            return str(int(value))
        return f"{value:g}"
    except ValueError:
        return token


def _extract_metric_numbers(text: str) -> list[str]:
    cleaned = _strip_identifiers_for_numeric_check(text)
    raw_tokens = _NUMERIC_TOKEN_PATTERN.findall(cleaned)
    normalized: list[str] = []
    seen: set[str] = set()
    for token in raw_tokens:
        core = _canonical_number_str(token)
        if core and core not in seen:
            seen.add(core)
            normalized.append(core)
    return normalized


def _is_numerical_claim(statement: str) -> bool:
    return bool(_extract_metric_numbers(statement))


def _is_cross_company_claim(claim: CitedClaim) -> bool:
    cited_tickers = {citation.company_ticker for citation in claim.citations}
    if len(cited_tickers) >= 2:
        return True
    mentioned = Router._extract_supported_companies(claim.statement)
    return len(mentioned) >= 2


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_TOKEN_PATTERN.findall(text.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _number_present_in_text(normalized_number: str, text: str) -> bool:
    target = _canonical_number_str(normalized_number)
    if not target:
        return False
    text_numbers = set(_extract_metric_numbers(text))
    if target in text_numbers:
        return True
    # Conservative formatting fallback for negative numbers:
    # A claim stating "-7515" must NOT match a positive "+7515", only a
    # parenthetical/signed negative already converted above.
    # For an unsigned positive like "7515" (e.g., "loss of $7,515 million"),
    # allow matching "-7515" when the text explicitly uses loss/parenthetical format.
    if not target.startswith("-") and f"-{target}" in text_numbers:
        return True
    return False


def _summarize_category(items: list[ClaimEvaluation]) -> CategoryMetrics:
    total = len(items)
    if total == 0:
        return CategoryMetrics(
            total=0,
            supported=0,
            unsupported=0,
            manual_review_count=0,
            hallucination_rate=0.0,
        )
    supported = sum(1 for item in items if item.status == ClaimSupportStatus.SUPPORTED)
    manual_review = sum(
        1 for item in items if item.status == ClaimSupportStatus.NEEDS_MANUAL_REVIEW
    )
    unsupported = sum(
        1 for item in items if item.status == ClaimSupportStatus.UNSUPPORTED
    )
    return CategoryMetrics(
        total=total,
        supported=supported,
        unsupported=unsupported,
        manual_review_count=manual_review,
        hallucination_rate=round(unsupported / total, 4),
    )


def _build_hallucination_breakdown(
    evaluations: list[ClaimEvaluation],
) -> HallucinationBreakdown:
    numerical = [e for e in evaluations if e.is_numerical]
    qualitative = [e for e in evaluations if not e.is_numerical]
    cross_company = [e for e in evaluations if e.is_cross_company]
    return HallucinationBreakdown(
        numerical=_summarize_category(numerical),
        qualitative=_summarize_category(qualitative),
        cross_company=_summarize_category(cross_company),
        overall=_summarize_category(evaluations),
    )


def _compute_retrieval_relevance(
    *,
    synthesis_result: SynthesisResult,
    evidence_by_id: dict[str, EvidenceChunk],
) -> float:
    if not evidence_by_id:
        return 0.0

    cited_chunks = [
        evidence_by_id[cit.chunk_id]
        for cit in synthesis_result.citations
        if cit.chunk_id in evidence_by_id
    ]
    sample = cited_chunks if cited_chunks else list(evidence_by_id.values())
    avg_similarity = sum(
        max(0.0, min(1.0, chunk.dense_similarity_score)) for chunk in sample
    ) / len(sample)

    total_companies = len(synthesis_result.companies)
    covered = max(0, total_companies - len(synthesis_result.missing_companies))
    coverage = covered / total_companies if total_companies > 0 else 0.0

    return round(avg_similarity * coverage, 4)


def _build_performance_metrics(
    *,
    model_name: str,
    usage: LLMUsage,
    timing: PipelineTiming | None,
    fallback_generation_ms: float,
) -> PerformanceMetrics:
    normalized_model = model_name.lower().strip()
    pricing = None
    for prefix, rates in _MODEL_PRICING_PER_1M.items():
        if normalized_model.startswith(prefix):
            pricing = rates
            break

    if pricing is None:
        cost = 0.0
        note = "Model not in pricing table; approximate cost reported as $0.00."
    else:
        in_rate, out_rate = pricing
        cost = round(
            (usage.prompt_tokens / 1_000_000.0) * in_rate
            + (usage.completion_tokens / 1_000_000.0) * out_rate,
            6,
        )
        note = (
            "Free-tier model ($0.00 estimated)."
            if in_rate == 0.0 and out_rate == 0.0
            else f"Estimated from published {model_name} token rates."
        )

    return PerformanceMetrics(
        total_latency_ms=timing.total_ms if timing is not None else fallback_generation_ms,
        retrieval_latency_ms=timing.retrieval_ms if timing is not None else 0.0,
        generation_latency_ms=(
            timing.generation_ms if timing is not None else fallback_generation_ms
        ),
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        approximate_cost_usd=cost,
        model_name=model_name,
        pricing_note=note,
    )
