"""
Verification tests for FinSight Gate 6C Risk Agent.
"""

from __future__ import annotations

import unittest

from src.agents.risk import (
    LLMRiskDraft,
    LLMRiskItemDraft,
    RiskAgent,
    RiskCategory,
    RiskGenerationResult,
)
from src.agents.llm import LLMUsage
from src.agents.router import AgentType, CompanyTicker, QueryType, Router
from src.models import Chunk, RetrievedChunk, SectionID


def _make_retrieved_chunk(
    *,
    ticker: str,
    company_name: str,
    year: int,
    section_id: SectionID,
    section_name: str,
    index: int,
    text: str,
    char_start: int = 500,
    char_end: int = 750,
    rrf_rank: int = 1,
) -> RetrievedChunk:
    chunk = Chunk(
        id=f"{ticker}_{year}_{section_id.value}_{index:03d}",
        company_ticker=ticker,
        company_name=company_name,
        filing_year=year,
        filing_type="10-K",
        section_id=section_id,
        section_name=section_name,
        text=text,
        char_start=char_start,
        char_end=char_end,
        token_count=45,
        chunk_index=index,
        total_chunks=20,
    )
    return RetrievedChunk(
        chunk=chunk,
        dense_similarity_score=0.81,
        dense_rank=rrf_rank,
        bm25_score=11.0,
        bm25_rank=rrf_rank,
        rrf_score=0.031,
        rrf_rank=rrf_rank,
    )


class _FakeHybridRetriever:
    def __init__(self, chunks_by_ticker: dict[str, list[RetrievedChunk]]) -> None:
        self._chunks_by_ticker = chunks_by_ticker
        self.calls: list[tuple[str, int, str | None]] = []

    def search(
        self,
        query: str,
        top_k: int = 8,
        company_ticker: str | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, top_k, company_ticker))
        if company_ticker is None:
            return []
        return list(self._chunks_by_ticker.get(company_ticker, []))[:top_k]


class _FakeRiskLLM:
    def __init__(self, draft: LLMRiskDraft, model_name: str = "fake-risk-llm") -> None:
        self._draft = draft
        self._model_name = model_name
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> RiskGenerationResult:
        self.calls.append((system_prompt, user_prompt))
        return RiskGenerationResult(
            draft=self._draft,
            model_name=self._model_name,
            usage=LLMUsage(prompt_tokens=200, completion_tokens=80, total_tokens=280),
        )


class TestRiskAgentGate6C(unittest.TestCase):
    def setUp(self) -> None:
        self.router = Router()

    def test_prioritizes_item_1a_and_preserves_quotes_and_citations(self) -> None:
        non_risk_chunk = _make_retrieved_chunk(
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            year=2026,
            section_id=SectionID.ITEM_1,
            section_name="Business",
            index=4,
            text="NVIDIA designs accelerated computing platforms.",
            rrf_rank=1,
        )
        item_1a_chunk = _make_retrieved_chunk(
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            year=2026,
            section_id=SectionID.ITEM_1A,
            section_name="Risk Factors",
            index=35,
            text="Our competitors could introduce alternative AI architectures that reduce demand for our GPUs.",
            char_start=4200,
            char_end=4296,
            rrf_rank=2,
        )

        retriever = _FakeHybridRetriever({"NVDA": [non_risk_chunk, item_1a_chunk]})
        llm = _FakeRiskLLM(
            LLMRiskDraft(
                risk_summary="NVIDIA discloses competitive risks in AI architectures.",
                material_risks=[
                    LLMRiskItemDraft(
                        company_ticker="nvda",
                        title="AI Competition",
                        category=RiskCategory.COMPETITIVE,
                        summary="Alternative AI architectures from competitors could reduce GPU demand.",
                        disclosure_framing="Disclosed as a potential material risk factor; no probability quantified.",
                        supporting_quotes=[
                            "Our competitors could introduce alternative AI architectures that reduce demand for our GPUs."
                        ],
                        cited_chunk_ids=["NVDA_2026_Item_1A_035"],
                    )
                ],
            )
        )

        decision = self.router.route("What risks does NVIDIA identify around AI competition?")
        result = RiskAgent(retriever=retriever, llm_client=llm).run(decision, top_k=5)

        self.assertEqual(retriever.calls, [(decision.query, 15, "NVDA")])
        self.assertEqual(result.item_1a_chunk_count, 1)
        self.assertEqual(result.fallback_non_item_1a_companies, [])
        self.assertEqual([c.chunk_id for c in result.retrieved_chunks], ["NVDA_2026_Item_1A_035"])
        self.assertIn("quantified probability", llm.calls[0][0])
        self.assertNotIn("NVDA_2026_Item_1_004", llm.calls[0][1])

        risk = result.material_risks[0]
        self.assertEqual(risk.company_ticker, "NVDA")
        self.assertTrue(risk.is_grounded)
        self.assertEqual(risk.citations[0].section_id, SectionID.ITEM_1A)
        self.assertEqual(risk.citations[0].char_start, 4200)
        self.assertEqual(risk.citations[0].char_end, 4296)
        self.assertEqual(len(risk.supporting_quotes), 1)

    def test_risk_comparison_retrieves_per_company(self) -> None:
        aapl_risk = _make_retrieved_chunk(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_1A,
            section_name="Risk Factors",
            index=10,
            text="Substantially all of our manufacturing is performed in whole or in part by outsourcing partners in Asia.",
        )
        nvda_risk = _make_retrieved_chunk(
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            year=2026,
            section_id=SectionID.ITEM_1A,
            section_name="Risk Factors",
            index=14,
            text="We rely on third-party foundries such as TSMC to manufacture our semiconductor products.",
        )

        retriever = _FakeHybridRetriever({"AAPL": [aapl_risk], "NVDA": [nvda_risk]})
        llm = _FakeRiskLLM(
            LLMRiskDraft(
                risk_summary="Both Apple and NVIDIA disclose third-party manufacturing supply-chain concentration risks.",
                material_risks=[
                    LLMRiskItemDraft(
                        company_ticker="AAPL",
                        title="Asian Manufacturing Concentration",
                        category=RiskCategory.SUPPLY_CHAIN,
                        summary="Reliance on outsourcing partners concentrated in Asia.",
                        disclosure_framing="Potential supply disruption risk without quantified probability.",
                        supporting_quotes=[
                            "Substantially all of our manufacturing is performed in whole or in part by outsourcing partners in Asia."
                        ],
                        cited_chunk_ids=["AAPL_2025_Item_1A_010"],
                    ),
                    LLMRiskItemDraft(
                        company_ticker="NVDA",
                        title="Foundry Dependency",
                        category=RiskCategory.SUPPLY_CHAIN,
                        summary="Reliance on third-party foundries such as TSMC.",
                        disclosure_framing="Potential supply constraint risk without quantified probability.",
                        supporting_quotes=[
                            "We rely on third-party foundries such as TSMC to manufacture our semiconductor products."
                        ],
                        cited_chunk_ids=["NVDA_2026_Item_1A_014"],
                    ),
                ],
            )
        )

        query = "Compare Apple's and NVIDIA's supply-chain risks"
        decision = self.router.route(query)
        self.assertEqual(decision.query_type, QueryType.COMPARISON)
        self.assertEqual(decision.agents, [AgentType.RISK, AgentType.SYNTHESIS])

        result = RiskAgent(retriever=retriever, llm_client=llm).run(decision, top_k=6)

        self.assertEqual(
            retriever.calls,
            [(query, 15, "AAPL"), (query, 15, "NVDA")],
        )
        self.assertEqual(result.item_1a_chunk_count, 2)
        self.assertEqual(len(result.material_risks), 2)
        self.assertIn("Risk Comparison", llm.calls[0][0])

    def test_falls_back_to_non_item_1a_when_no_item_1a_retrieved(self) -> None:
        item_7_chunk = _make_retrieved_chunk(
            ticker="META",
            company_name="Meta Platforms, Inc.",
            year=2026,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=19,
            text="Regulatory developments in Europe may adversely impact advertising revenue.",
        )
        retriever = _FakeHybridRetriever({"META": [item_7_chunk]})
        llm = _FakeRiskLLM(
            LLMRiskDraft(
                risk_summary="Meta faces European regulatory risk impacting advertising.",
                material_risks=[
                    LLMRiskItemDraft(
                        company_ticker="META",
                        title="European Regulatory Impact",
                        category=RiskCategory.REGULATORY_LEGAL,
                        summary="Regulatory developments in Europe could adversely affect ad revenue.",
                        disclosure_framing="Disclosed qualitative risk in MD&A.",
                        supporting_quotes=[
                            "Regulatory developments in Europe may adversely impact advertising revenue."
                        ],
                        cited_chunk_ids=["META_2026_Item_7_019"],
                    )
                ],
            )
        )

        decision = self.router.route("What risks does Meta identify for its business?")
        result = RiskAgent(retriever=retriever, llm_client=llm).run(decision)

        self.assertEqual(result.item_1a_chunk_count, 0)
        self.assertEqual(result.fallback_non_item_1a_companies, [CompanyTicker.META])
        self.assertTrue(any("Item 1A" in note for note in result.limitations))
        self.assertTrue(result.material_risks[0].is_grounded)

    def test_filters_invalid_citations_and_tracks_ungrounded_risks(self) -> None:
        meta_chunk = _make_retrieved_chunk(
            ticker="META",
            company_name="Meta Platforms, Inc.",
            year=2026,
            section_id=SectionID.ITEM_1A,
            section_name="Risk Factors",
            index=52,
            text="Privacy regulations could restrict our ability to target ads.",
        )
        retriever = _FakeHybridRetriever({"META": [meta_chunk]})
        llm = _FakeRiskLLM(
            LLMRiskDraft(
                risk_summary="Privacy regulations pose risks.",
                material_risks=[
                    LLMRiskItemDraft(
                        company_ticker="META",
                        title="Ad Targeting Regulation",
                        category=RiskCategory.REGULATORY_LEGAL,
                        summary="Privacy regulations may restrict ad targeting.",
                        disclosure_framing="Qualitative risk disclosure.",
                        supporting_quotes=["Privacy regulations could restrict our ability to target ads."],
                        cited_chunk_ids=["META_2026_Item_1A_052", "FAKE_ID_999"],
                    ),
                    LLMRiskItemDraft(
                        company_ticker="META",
                        title="Hallucinated Risk",
                        category=RiskCategory.OTHER,
                        summary="Unsupported risk.",
                        disclosure_framing="Unsupported.",
                        supporting_quotes=[],
                        cited_chunk_ids=["META_2026_Item_1A_999"],
                    ),
                ],
            )
        )

        decision = self.router.route("What risks does Meta identify for its business?")
        result = RiskAgent(retriever=retriever, llm_client=llm).run(decision)

        self.assertEqual(
            result.invalid_citations_removed,
            ["FAKE_ID_999", "META_2026_Item_1A_999"],
        )
        self.assertEqual(result.ungrounded_risk_count, 1)
        self.assertTrue(result.material_risks[0].is_grounded)
        self.assertFalse(result.material_risks[1].is_grounded)

    def test_empty_retrieval_short_circuits_without_calling_llm(self) -> None:
        retriever = _FakeHybridRetriever({"NVDA": []})
        llm = _FakeRiskLLM(LLMRiskDraft(risk_summary="unused", material_risks=[]))

        decision = self.router.route("What are NVIDIA's main risk factors?")
        result = RiskAgent(retriever=retriever, llm_client=llm).run(decision)

        self.assertEqual(llm.calls, [])
        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.missing_companies, [CompanyTicker.NVDA])
        self.assertEqual(result.model_name, "none")

    def test_rejects_clarification_required_and_non_risk_routes(self) -> None:
        retriever = _FakeHybridRetriever({})
        llm = _FakeRiskLLM(LLMRiskDraft(risk_summary="unused", material_risks=[]))
        agent = RiskAgent(retriever=retriever, llm_client=llm)

        clarify = self.router.route("What are the main risk factors?")
        with self.assertRaises(ValueError):
            agent.run(clarify)

        fundamental = self.router.route("What was Apple's revenue growth in 2025?")
        self.assertNotIn(AgentType.RISK, fundamental.agents)
        with self.assertRaises(ValueError):
            agent.run(fundamental)

        self.assertEqual(retriever.calls, [])
        self.assertEqual(llm.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
