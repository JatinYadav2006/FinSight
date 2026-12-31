"""
Verification tests for FinSight Gate 6D Synthesis Agent.
"""

from __future__ import annotations

import unittest

from src.agents.common import Citation, CitedClaim, EvidenceChunk
from src.agents.llm import LLMUsage
from src.agents.research import ResearchResult
from src.agents.risk import MaterialRiskItem, RiskCategory, RiskResult
from src.agents.router import AgentType, CompanyTicker, QueryType, Router
from src.agents.synthesis import (
    LLMSynthesisClaimDraft,
    LLMSynthesisConflictDraft,
    LLMSynthesisDraft,
    SynthesisAgent,
    SynthesisGenerationResult,
)
from src.models import SectionID


def _make_evidence(
    *,
    ticker: str,
    company_name: str,
    year: int,
    section_id: SectionID,
    section_name: str,
    index: int,
    text: str,
    dense_similarity: float = 0.85,
) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=f"{ticker}_{year}_{section_id.value}_{index:03d}",
        company_ticker=ticker,
        company_name=company_name,
        filing_year=year,
        filing_type="10-K",
        section_id=section_id,
        section_name=section_name,
        text=text,
        char_start=100,
        char_end=100 + len(text),
        dense_similarity_score=dense_similarity,
        dense_rank=1,
        bm25_score=10.0,
        bm25_rank=1,
        rrf_score=0.032,
        rrf_rank=1,
    )


def _citation_from_evidence(chunk: EvidenceChunk, quote: str | None = None) -> Citation:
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


class _FakeSynthesisLLM:
    def __init__(
        self,
        draft: LLMSynthesisDraft,
        model_name: str = "fake-synthesis-llm",
    ) -> None:
        self._draft = draft
        self._model_name = model_name
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> SynthesisGenerationResult:
        self.calls.append((system_prompt, user_prompt))
        return SynthesisGenerationResult(
            draft=self._draft,
            model_name=self._model_name,
            usage=LLMUsage(prompt_tokens=300, completion_tokens=110, total_tokens=410),
        )


class TestSynthesisAgentGate6D(unittest.TestCase):
    def setUp(self) -> None:
        self.router = Router()

    def test_combines_research_and_risk_with_confidence_score(self) -> None:
        aapl_sales = _make_evidence(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=3,
            text="Total net sales were $416.2 billion in fiscal 2025.",
            dense_similarity=0.88,
        )
        aapl_risk = _make_evidence(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_1A,
            section_name="Risk Factors",
            index=10,
            text="Supply chain concentration in Asia exposes manufacturing to disruptions.",
            dense_similarity=0.82,
        )

        decision = self.router.route(
            "What were Apple's 2025 net sales and main supply-chain risks?"
        )
        self.assertEqual(
            decision.agents,
            [AgentType.RESEARCH, AgentType.RISK, AgentType.SYNTHESIS],
        )

        research_result = ResearchResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=decision.companies,
            draft_answer="Apple net sales were $416.2 billion in fiscal 2025.",
            claims=[
                CitedClaim(
                    statement="Apple reported $416.2 billion in fiscal 2025 net sales.",
                    citations=[_citation_from_evidence(aapl_sales)],
                    is_grounded=True,
                )
            ],
            evidence_by_company={CompanyTicker.AAPL: [aapl_sales]},
            retrieved_chunks=[aapl_sales],
            model_name="fake-research",
        )
        risk_result = RiskResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=decision.companies,
            risk_summary="Apple faces Asian manufacturing supply-chain concentration risk.",
            material_risks=[
                MaterialRiskItem(
                    company_ticker="AAPL",
                    title="Manufacturing Concentration",
                    category=RiskCategory.SUPPLY_CHAIN,
                    summary="Concentration of outsourcing partners in Asia.",
                    disclosure_framing="Disclosed without quantified probability.",
                    supporting_quotes=[aapl_risk.text],
                    citations=[_citation_from_evidence(aapl_risk, aapl_risk.text)],
                    is_grounded=True,
                )
            ],
            evidence_by_company={CompanyTicker.AAPL: [aapl_risk]},
            retrieved_chunks=[aapl_risk],
            item_1a_chunk_count=1,
            model_name="fake-risk",
        )

        llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer=(
                    "Apple generated $416.2 billion in fiscal 2025 net sales while "
                    "disclosing supply-chain concentration risk in Asia."
                ),
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Apple generated $416.2 billion in fiscal 2025 net sales.",
                        cited_chunk_ids=[aapl_sales.chunk_id],
                    ),
                    LLMSynthesisClaimDraft(
                        statement="Apple's Asian manufacturing concentration poses supply-chain disruption risk.",
                        cited_chunk_ids=[aapl_risk.chunk_id],
                    ),
                ],
            )
        )

        result = SynthesisAgent(llm_client=llm).run(
            decision,
            research_result=research_result,
            risk_result=risk_result,
        )

        self.assertIn("=== Research Agent Findings ===", llm.calls[0][1])
        self.assertIn("=== Risk Agent Findings ===", llm.calls[0][1])
        self.assertEqual(len(result.citations), 2)
        self.assertEqual(result.ungrounded_claim_count, 0)
        self.assertEqual(result.invalid_citations_removed, [])
        self.assertFalse(result.insufficient_evidence)
        # citation_accuracy=1.0, retrieval_relevance=mean(0.88, 0.82)=0.85, hallucination_rate=0.0
        # confidence = 1.0*0.4 + 0.85*0.4 + 1.0*0.2 = 0.94
        self.assertEqual(result.confidence_breakdown.citation_accuracy, 1.0)
        self.assertEqual(result.confidence_breakdown.retrieval_relevance, 0.85)
        self.assertEqual(result.confidence_breakdown.hallucination_rate, 0.0)
        self.assertEqual(result.confidence_score, 0.94)

    def test_multi_company_comparison_and_conflict_reporting(self) -> None:
        msft_chunk = _make_evidence(
            ticker="MSFT",
            company_name="Microsoft Corporation",
            year=2026,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=1,
            text="Intelligent Cloud revenue grew 21% in fiscal 2026.",
            dense_similarity=0.80,
        )
        googl_chunk = _make_evidence(
            ticker="GOOGL",
            company_name="Alphabet Inc.",
            year=2026,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=14,
            text="Google Cloud operating margins expanded as enterprise demand scaled.",
            dense_similarity=0.80,
        )

        decision = self.router.route("Compare Microsoft and Google's cloud businesses.")
        research_result = ResearchResult(
            query=decision.query,
            query_type=QueryType.COMPARISON,
            companies=[CompanyTicker.MSFT, CompanyTicker.GOOGL],
            draft_answer="Microsoft and Google both report cloud growth.",
            claims=[
                CitedClaim(
                    statement="Microsoft Intelligent Cloud grew 21%.",
                    citations=[_citation_from_evidence(msft_chunk)],
                    is_grounded=True,
                ),
                CitedClaim(
                    statement="Google Cloud margins expanded.",
                    citations=[_citation_from_evidence(googl_chunk)],
                    is_grounded=True,
                ),
            ],
            evidence_by_company={
                CompanyTicker.MSFT: [msft_chunk],
                CompanyTicker.GOOGL: [googl_chunk],
            },
            retrieved_chunks=[msft_chunk, googl_chunk],
            model_name="fake-research",
        )

        llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer="Microsoft and Google report distinct cloud metrics across their filings.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Microsoft Intelligent Cloud revenue grew 21%.",
                        cited_chunk_ids=[msft_chunk.chunk_id],
                    ),
                    LLMSynthesisClaimDraft(
                        statement="Google Cloud operating margins expanded.",
                        cited_chunk_ids=[googl_chunk.chunk_id],
                    ),
                ],
                conflicts_or_inconsistencies=[
                    LLMSynthesisConflictDraft(
                        topic="Segment Reporting Basis",
                        description="Microsoft reports Intelligent Cloud whereas Alphabet reports Google Cloud.",
                        affected_companies=["msft", "googl"],
                        resolution_status="resolved",
                        cited_chunk_ids=[msft_chunk.chunk_id, googl_chunk.chunk_id],
                    )
                ],
            )
        )

        result = SynthesisAgent(llm_client=llm).run(
            decision,
            research_result=research_result,
        )

        self.assertIn("Multi-Company Comparison", llm.calls[0][0])
        self.assertEqual(len(result.conflicts_or_inconsistencies), 1)
        conflict = result.conflicts_or_inconsistencies[0]
        self.assertEqual(conflict.affected_companies, ["MSFT", "GOOGL"])
        self.assertEqual(conflict.resolution_status, "resolved")
        self.assertEqual(len(conflict.citations), 2)
        self.assertEqual(result.missing_companies, [])

    def test_strips_fabricated_citations_and_penalizes_confidence(self) -> None:
        nvda_chunk = _make_evidence(
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            year=2026,
            section_id=SectionID.ITEM_1,
            section_name="Business",
            index=9,
            text="Data Center architecture accelerates AI computing.",
            dense_similarity=0.80,
        )
        decision = self.router.route("What are NVIDIA's main AI businesses?")
        research_result = ResearchResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=[CompanyTicker.NVDA],
            draft_answer="NVIDIA focuses on Data Center AI.",
            claims=[
                CitedClaim(
                    statement="NVIDIA Data Center accelerates AI computing.",
                    citations=[_citation_from_evidence(nvda_chunk)],
                    is_grounded=True,
                )
            ],
            evidence_by_company={CompanyTicker.NVDA: [nvda_chunk]},
            retrieved_chunks=[nvda_chunk],
            model_name="fake-research",
        )

        llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer="NVIDIA focuses on Data Center AI.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="NVIDIA Data Center accelerates AI computing.",
                        cited_chunk_ids=[nvda_chunk.chunk_id],
                    ),
                    LLMSynthesisClaimDraft(
                        statement="Unsupported fabricated claim.",
                        cited_chunk_ids=["NVDA_2026_Item_1_999"],
                    ),
                ],
            )
        )

        result = SynthesisAgent(llm_client=llm).run(
            decision,
            research_result=research_result,
        )

        self.assertEqual(result.invalid_citations_removed, ["NVDA_2026_Item_1_999"])
        self.assertEqual(result.ungrounded_claim_count, 1)
        self.assertTrue(result.claims[0].is_grounded)
        self.assertFalse(result.claims[1].is_grounded)
        # 1/2 claims grounded & 1/2 refs valid => citation_accuracy=0.25, hallucination_rate=0.5
        self.assertEqual(result.confidence_breakdown.citation_accuracy, 0.25)
        self.assertEqual(result.confidence_breakdown.hallucination_rate, 0.5)
        self.assertLess(result.confidence_score, 0.6)

    def test_missing_company_coverage_reduces_relevance_and_flags_insufficient(self) -> None:
        msft_chunk = _make_evidence(
            ticker="MSFT",
            company_name="Microsoft Corporation",
            year=2026,
            section_id=SectionID.ITEM_1,
            section_name="Business",
            index=0,
            text="Microsoft Azure delivers cloud services.",
            dense_similarity=0.80,
        )
        decision = self.router.route("Compare Microsoft and Google's cloud businesses.")
        research_result = ResearchResult(
            query=decision.query,
            query_type=QueryType.COMPARISON,
            companies=[CompanyTicker.MSFT, CompanyTicker.GOOGL],
            draft_answer="Only Microsoft evidence was retrieved.",
            claims=[
                CitedClaim(
                    statement="Microsoft Azure delivers cloud services.",
                    citations=[_citation_from_evidence(msft_chunk)],
                    is_grounded=True,
                )
            ],
            evidence_by_company={
                CompanyTicker.MSFT: [msft_chunk],
                CompanyTicker.GOOGL: [],
            },
            retrieved_chunks=[msft_chunk],
            missing_companies=[CompanyTicker.GOOGL],
            insufficient_evidence=True,
            model_name="fake-research",
        )

        llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer="Microsoft Azure delivers cloud services; Alphabet evidence was unavailable.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Microsoft Azure delivers cloud services.",
                        cited_chunk_ids=[msft_chunk.chunk_id],
                    )
                ],
                insufficient_evidence=True,
            )
        )

        result = SynthesisAgent(llm_client=llm).run(
            decision,
            research_result=research_result,
        )

        self.assertEqual(result.missing_companies, [CompanyTicker.GOOGL])
        self.assertTrue(result.insufficient_evidence)
        # 1 of 2 companies covered => retrieval_relevance = 0.80 * 0.5 = 0.40
        self.assertEqual(result.confidence_breakdown.retrieval_relevance, 0.4)

    def test_empty_evidence_short_circuits_with_zero_confidence(self) -> None:
        decision = self.router.route("What was Apple's net sales in 2025?")
        empty_research = ResearchResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=[CompanyTicker.AAPL],
            draft_answer="Insufficient evidence.",
            evidence_by_company={CompanyTicker.AAPL: []},
            retrieved_chunks=[],
            insufficient_evidence=True,
            missing_companies=[CompanyTicker.AAPL],
            model_name="none",
        )
        llm = _FakeSynthesisLLM(LLMSynthesisDraft(final_answer="unused", claims=[]))

        result = SynthesisAgent(llm_client=llm).run(
            decision,
            research_result=empty_research,
        )

        self.assertEqual(llm.calls, [])
        self.assertEqual(result.confidence_score, 0.0)
        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.model_name, "none")

    def test_validates_specialist_preconditions(self) -> None:
        llm = _FakeSynthesisLLM(LLMSynthesisDraft(final_answer="unused", claims=[]))
        agent = SynthesisAgent(llm_client=llm)

        clarify = self.router.route("What was revenue in 2025?")
        with self.assertRaises(ValueError):
            agent.run(clarify)

        mixed_decision = self.router.route(
            "What were Apple's 2025 net sales and main supply-chain risks?"
        )
        only_research = ResearchResult(
            query=mixed_decision.query,
            query_type=mixed_decision.query_type,
            companies=mixed_decision.companies,
            draft_answer="draft",
            retrieved_chunks=[],
            model_name="none",
        )
        with self.assertRaises(ValueError):
            agent.run(mixed_decision, research_result=only_research, risk_result=None)

        self.assertEqual(llm.calls, [])

    def test_passes_only_cited_chunks_and_compacts_whitespace(self) -> None:
        cited_chunk = _make_evidence(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_8,
            section_name="Financial Statements",
            index=1,
            text="Total   net   sales\n\nwere   $416,161   million.",
        )
        uncited_chunk = _make_evidence(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=9,
            text="UNUSED_NOISE_CHUNK_TEXT_THAT_SHOULD_NOT_BE_SENT",
        )

        decision = self.router.route("What was Apple's net sales in 2025?")
        research_result = ResearchResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=decision.companies,
            draft_answer="Apple reported $416,161 million in net sales.",
            claims=[
                CitedClaim(
                    statement="Apple reported $416,161 million in net sales.",
                    citations=[_citation_from_evidence(cited_chunk)],
                    is_grounded=True,
                )
            ],
            evidence_by_company={CompanyTicker.AAPL: [cited_chunk, uncited_chunk]},
            retrieved_chunks=[cited_chunk, uncited_chunk],
            model_name="fake-research",
        )
        llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer="Apple net sales were $416,161 million.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Apple net sales were $416,161 million.",
                        cited_chunk_ids=[cited_chunk.chunk_id],
                    )
                ],
            )
        )

        result = SynthesisAgent(llm_client=llm).run(
            decision,
            research_result=research_result,
        )
        sent_prompt = llm.calls[0][1]
        self.assertIn(cited_chunk.chunk_id, sent_prompt)
        self.assertIn("Total net sales were $416,161 million.", sent_prompt)
        self.assertNotIn(uncited_chunk.chunk_id, sent_prompt)
        self.assertNotIn("UNUSED_NOISE_CHUNK_TEXT_THAT_SHOULD_NOT_BE_SENT", sent_prompt)
        self.assertEqual(len(result.citations), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
