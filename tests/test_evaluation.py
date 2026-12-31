"""
Verification tests for FinSight Gate 7 Evaluation Layer.
"""

from __future__ import annotations

import unittest

from src.agents.common import Citation, CitedClaim, EvidenceChunk
from src.agents.llm import LLMUsage
from src.agents.pipeline import PipelineResult, PipelineTiming
from src.agents.research import ResearchResult
from src.agents.router import CompanyTicker, QueryType, Router
from src.agents.synthesis import ConfidenceBreakdown, SynthesisResult
from src.evaluation.evaluator import (
    AnswerEvaluator,
    ClaimSupportStatus,
    LLMClaimVerdict,
    LLMEvaluationJudgment,
)
from src.models import SectionID


def _make_chunk(
    *,
    ticker: str,
    company_name: str,
    year: int,
    section_id: SectionID,
    index: int,
    text: str,
    similarity: float = 0.85,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=f"{ticker}_{year}_{section_id.value}_{index:03d}",
        company_ticker=ticker,
        company_name=company_name,
        filing_year=year,
        filing_type="10-K",
        section_id=section_id,
        section_name="Management's Discussion and Analysis",
        text=text,
        char_start=100,
        char_end=100 + len(text),
        dense_similarity_score=similarity,
        dense_rank=1,
        bm25_score=10.0,
        bm25_rank=1,
        rrf_score=0.032,
        rrf_rank=1,
    )


def _cite(chunk: EvidenceChunk, quote: str | None = None) -> Citation:
    return Citation(
        chunk_id=chunk.chunk_id,
        company_ticker=chunk.company_ticker,
        company_name=chunk.company_name,
        filing_year=chunk.filing_year,
        filing_type=chunk.filing_type,
        section_id=chunk.section_id,
        section_name=chunk.section_name,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        quote=quote,
    )


class _FakeJudge:
    def __init__(self, verdicts: list[LLMClaimVerdict]) -> None:
        self._verdicts = verdicts

    def judge(self, *, system_prompt: str, user_prompt: str) -> LLMEvaluationJudgment:
        return LLMEvaluationJudgment(verdicts=self._verdicts)


class TestAnswerEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.router = Router()

    def test_tracks_numerical_qualitative_and_cross_company_claims_separately(self) -> None:
        aapl = _make_chunk(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_7,
            index=3,
            text="Total net sales increased 6% to $416.2 billion in fiscal 2025.",
            similarity=0.88,
        )
        nvda = _make_chunk(
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            year=2026,
            section_id=SectionID.ITEM_1A,
            index=14,
            text="We rely on third-party foundries and outsourcing partners in Asia.",
            similarity=0.82,
        )

        aapl_risk = _make_chunk(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_1A,
            index=10,
            text="Our outsourcing partners and manufacturing operations are concentrated in Asia.",
            similarity=0.84,
        )

        decision = self.router.route("Compare Apple and NVIDIA")
        research = ResearchResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=decision.companies,
            draft_answer="Summary",
            retrieved_chunks=[aapl, aapl_risk, nvda],
            model_name="gemini-2.5-flash",
            retrieval_ms=18.5,
            generation_ms=110.0,
        )
        synthesis = SynthesisResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=decision.companies,
            final_answer="Combined comparison answer.",
            claims=[
                CitedClaim(
                    statement="Apple net sales increased 6% to $416.2 billion in fiscal 2025.",
                    citations=[_cite(aapl)],
                    is_grounded=True,
                ),
                CitedClaim(
                    statement="In its 2026 10-K, NVIDIA discloses reliance on third-party foundries in Asia.",
                    citations=[_cite(nvda)],
                    is_grounded=True,
                ),
                CitedClaim(
                    statement="Both Apple and NVIDIA rely on manufacturing and outsourcing partners in Asia.",
                    citations=[_cite(aapl_risk), _cite(nvda)],
                    is_grounded=True,
                ),
            ],
            citations=[_cite(aapl), _cite(aapl_risk), _cite(nvda)],
            confidence_score=0.9,
            confidence_breakdown=ConfidenceBreakdown(
                citation_accuracy=1.0,
                retrieval_relevance=0.85,
                hallucination_rate=0.0,
                confidence=0.94,
            ),
            model_name="gemini-2.5-flash",
            generation_ms=90.0,
        )
        pipeline_result = PipelineResult(
            query=decision.query,
            status="completed",
            routing_decision=decision,
            research_result=research,
            synthesis_result=synthesis,
            final_answer=synthesis.final_answer,
            confidence_score=0.94,
            timing=PipelineTiming(
                routing_ms=1.0,
                retrieval_ms=18.5,
                generation_ms=200.0,
                total_ms=225.0,
            ),
            total_usage=LLMUsage(
                prompt_tokens=1000,
                completion_tokens=400,
                total_tokens=1400,
            ),
        )

        report = AnswerEvaluator().evaluate(pipeline_result)

        self.assertEqual(report.evaluation_method, "deterministic")
        self.assertEqual(report.hallucination_breakdown.numerical.total, 1)
        self.assertEqual(report.hallucination_breakdown.numerical.supported, 1)
        # Claim 2 ("2026 10-K") and Claim 3 are qualitative (identifiers excluded).
        self.assertEqual(report.hallucination_breakdown.qualitative.total, 2)
        self.assertEqual(report.hallucination_breakdown.qualitative.supported, 2)
        self.assertEqual(report.hallucination_breakdown.cross_company.total, 1)
        self.assertEqual(report.hallucination_breakdown.cross_company.supported, 1)
        self.assertEqual(report.overall_hallucination_rate, 0.0)
        self.assertEqual(report.citation_accuracy, 1.0)
        self.assertEqual(report.performance.retrieval_latency_ms, 18.5)
        self.assertEqual(report.performance.generation_latency_ms, 200.0)
        self.assertEqual(report.performance.approximate_cost_usd, 0.0)

    def test_detects_numerical_hallucination_and_bad_quote(self) -> None:
        aapl = _make_chunk(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_7,
            index=3,
            text="Total net sales were $416.2 billion in fiscal 2025.",
            similarity=0.85,
        )
        decision = self.router.route("What was Apple's net sales in 2025?")
        synthesis = SynthesisResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=[CompanyTicker.AAPL],
            final_answer="Apple net sales were $500.0 billion.",
            claims=[
                CitedClaim(
                    statement="Apple net sales were $500.0 billion in fiscal 2025.",
                    citations=[_cite(aapl)],
                    is_grounded=True,
                    dropped_invalid_chunk_ids=["FAKE_CHUNK_1"],
                ),
                CitedClaim(
                    statement="Apple operates globally with strong hardware demand.",
                    citations=[_cite(aapl, quote="Nonexistent quote in filing")],
                    is_grounded=True,
                ),
            ],
            citations=[_cite(aapl)],
            confidence_score=0.5,
            confidence_breakdown=ConfidenceBreakdown(
                citation_accuracy=0.5,
                retrieval_relevance=0.85,
                hallucination_rate=0.5,
                confidence=0.64,
            ),
            model_name="gpt-4o-mini",
        )

        report = AnswerEvaluator().evaluate_synthesis(
            synthesis,
            evidence_by_id={aapl.chunk_id: aapl},
            total_usage=LLMUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000, total_tokens=2_000_000),
        )

        self.assertEqual(report.claim_evaluations[0].status, ClaimSupportStatus.UNSUPPORTED)
        self.assertEqual(report.claim_evaluations[0].missing_numbers, ["500"])
        self.assertEqual(report.claim_evaluations[1].status, ClaimSupportStatus.UNSUPPORTED)
        self.assertEqual(report.overall_hallucination_rate, 1.0)
        self.assertEqual(report.performance.approximate_cost_usd, 0.75)

    def test_financial_formatting_equivalence_and_sign_safety(self) -> None:
        googl = _make_chunk(
            ticker="GOOGL",
            company_name="Alphabet Inc.",
            year=2026,
            section_id=SectionID.ITEM_7,
            index=18,
            text=(
                "Google Services $ 139,404 Google Cloud 13,910 "
                "Other Bets (7,515) Operating margin 32 % gross margin 71.10 %"
            ),
        )
        synthesis = SynthesisResult(
            query="Alphabet segment operating income",
            query_type=QueryType.FUNDAMENTAL,
            companies=[CompanyTicker.GOOGL],
            final_answer="Alphabet segments.",
            claims=[
                # Parenthetical negative (7,515) matches -$7,515 and quote normalization.
                CitedClaim(
                    statement=(
                        "Google Services earned $139,404 million, Other Bets had -$7,515 million, "
                        "and operating margin was 32% (gross margin 71.1%)."
                    ),
                    citations=[
                        _cite(
                            googl,
                            quote="Google Services $139,404 Google Cloud 13,910 Other Bets -$7,515 Operating margin 32%",
                        )
                    ],
                    is_grounded=True,
                ),
                # Negative claim MUST NOT match positive 13,910!
                CitedClaim(
                    statement="Google Cloud posted -$13,910 million operating income.",
                    citations=[_cite(googl)],
                    is_grounded=True,
                ),
            ],
            citations=[_cite(googl)],
            confidence_score=0.5,
            confidence_breakdown=ConfidenceBreakdown(
                citation_accuracy=0.5,
                retrieval_relevance=0.85,
                hallucination_rate=0.5,
                confidence=0.64,
            ),
            model_name="gemini-2.5-flash",
        )
        report = AnswerEvaluator().evaluate_synthesis(
            synthesis,
            evidence_by_id={googl.chunk_id: googl},
        )
        self.assertEqual(report.claim_evaluations[0].status, ClaimSupportStatus.SUPPORTED)
        self.assertTrue(report.claim_evaluations[0].citation_evaluations[0].quote_verified)
        self.assertEqual(report.claim_evaluations[1].status, ClaimSupportStatus.UNSUPPORTED)
        self.assertEqual(report.claim_evaluations[1].missing_numbers, ["-13910"])

    def test_low_overlap_paraphrase_flagged_for_manual_review_not_auto_supported(self) -> None:
        meta = _make_chunk(
            ticker="META",
            company_name="Meta Platforms, Inc.",
            year=2026,
            section_id=SectionID.ITEM_1A,
            index=83,
            text="Compliance with our FTC consent order and GDPR requires significant operational resources.",
        )
        synthesis = SynthesisResult(
            query="Meta compliance obligations",
            query_type=QueryType.RISK,
            companies=[CompanyTicker.META],
            final_answer="Summary paraphrase.",
            claims=[
                CitedClaim(
                    statement="Extensive global oversight frameworks impose heavy ongoing burdens on executive teams.",
                    citations=[_cite(meta)],
                    is_grounded=True,
                )
            ],
            citations=[_cite(meta)],
            confidence_score=0.5,
            confidence_breakdown=ConfidenceBreakdown(
                citation_accuracy=0.0,
                retrieval_relevance=0.85,
                hallucination_rate=1.0,
                confidence=0.34,
            ),
            model_name="gemini-2.5-flash",
        )
        report = AnswerEvaluator().evaluate_synthesis(
            synthesis,
            evidence_by_id={meta.chunk_id: meta},
        )
        ev = report.claim_evaluations[0]
        self.assertEqual(ev.status, ClaimSupportStatus.NEEDS_MANUAL_REVIEW)
        self.assertFalse(ev.citation_evaluations[0].is_supported)
        self.assertTrue(ev.citation_evaluations[0].needs_manual_review)
        self.assertEqual(report.citation_accuracy, 0.0)
        self.assertEqual(report.hallucination_breakdown.overall.manual_review_count, 1)

    def test_optional_llm_judge_and_async_evaluation(self) -> None:
        msft = _make_chunk(
            ticker="MSFT",
            company_name="Microsoft Corporation",
            year=2026,
            section_id=SectionID.ITEM_7,
            index=1,
            text="Intelligent Cloud revenue grew driven by Azure cloud services.",
        )
        decision = self.router.route("What are Microsoft's cloud drivers?")
        research = ResearchResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=[CompanyTicker.MSFT],
            draft_answer="Azure drives cloud growth.",
            retrieved_chunks=[msft],
            model_name="fake",
        )
        synthesis = SynthesisResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=[CompanyTicker.MSFT],
            final_answer="Azure drives Microsoft's cloud growth.",
            claims=[
                CitedClaim(
                    statement="Azure drives Microsoft's cloud growth.",
                    citations=[_cite(msft)],
                    is_grounded=True,
                )
            ],
            citations=[_cite(msft)],
            confidence_score=0.9,
            confidence_breakdown=ConfidenceBreakdown(
                citation_accuracy=1.0,
                retrieval_relevance=0.85,
                hallucination_rate=0.0,
                confidence=0.94,
            ),
            model_name="fake",
        )
        pipeline_result = PipelineResult(
            query=decision.query,
            status="completed",
            routing_decision=decision,
            research_result=research,
            synthesis_result=synthesis,
            final_answer=synthesis.final_answer,
            confidence_score=0.94,
            timing=PipelineTiming(total_ms=50.0),
        )

        judge = _FakeJudge(
            verdicts=[
                LLMClaimVerdict(
                    claim_index=0,
                    supported=False,
                    reason="Overstates causality beyond chunk wording.",
                )
            ]
        )
        evaluator = AnswerEvaluator(llm_judge=judge)
        try:
            future = evaluator.evaluate_async(pipeline_result)
            report = future.result(timeout=5)
        finally:
            evaluator.close()

        self.assertEqual(report.evaluation_method, "hybrid_llm_judge")
        self.assertEqual(report.claim_evaluations[0].status, ClaimSupportStatus.UNSUPPORTED)
        self.assertIn("LLM judge", report.claim_evaluations[0].reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
