"""
End-to-end verification tests for FinSightPipeline (Gates 6A-6D combined).
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from src.agents.llm import LLMUsage
from src.agents.pipeline import FinSightPipeline
from src.agents.research import (
    LLMClaimDraft,
    LLMGenerationResult,
    LLMResearchDraft,
    ResearchAgent,
)
from src.agents.risk import (
    LLMRiskDraft,
    LLMRiskItemDraft,
    RiskAgent,
    RiskCategory,
    RiskGenerationResult,
)
from src.agents.router import AgentType, CompanyTicker, Router
from src.agents.synthesis import (
    LLMSynthesisClaimDraft,
    LLMSynthesisDraft,
    SynthesisAgent,
    SynthesisGenerationResult,
)
from src.models import Chunk, RetrievedChunk, SectionID


def _make_retrieved(
    *,
    ticker: str,
    company_name: str,
    year: int,
    section_id: SectionID,
    section_name: str,
    index: int,
    text: str,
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
        char_start=200,
        char_end=200 + len(text),
        token_count=30,
        chunk_index=index,
        total_chunks=10,
    )
    return RetrievedChunk(
        chunk=chunk,
        dense_similarity_score=0.86,
        dense_rank=1,
        bm25_score=10.5,
        bm25_rank=1,
        rrf_score=0.032,
        rrf_rank=1,
    )


class _FakeRetriever:
    def __init__(self, data: dict[str, list[RetrievedChunk]]) -> None:
        self._data = data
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
        return list(self._data.get(company_ticker, []))[:top_k]


class _FakeResearchLLM:
    def __init__(self, draft: LLMResearchDraft) -> None:
        self._draft = draft
        self.call_count = 0

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMGenerationResult:
        self.call_count += 1
        return LLMGenerationResult(
            draft=self._draft,
            model_name="fake-research",
            usage=LLMUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )


class _FakeRiskLLM:
    def __init__(self, draft: LLMRiskDraft) -> None:
        self._draft = draft
        self.call_count = 0

    def generate(self, *, system_prompt: str, user_prompt: str) -> RiskGenerationResult:
        self.call_count += 1
        return RiskGenerationResult(
            draft=self._draft,
            model_name="fake-risk",
            usage=LLMUsage(prompt_tokens=120, completion_tokens=60, total_tokens=180),
        )


class _FakeSynthesisLLM:
    def __init__(self, draft: LLMSynthesisDraft) -> None:
        self._draft = draft
        self.call_count = 0

    def generate(
        self, *, system_prompt: str, user_prompt: str
    ) -> SynthesisGenerationResult:
        self.call_count += 1
        return SynthesisGenerationResult(
            draft=self._draft,
            model_name="fake-synthesis",
            usage=LLMUsage(prompt_tokens=140, completion_tokens=70, total_tokens=210),
        )


class TestFinSightPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.aapl_sales = _make_retrieved(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=3,
            text="Total net sales were $416.2 billion in fiscal 2025.",
        )
        self.aapl_risk = _make_retrieved(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_1A,
            section_name="Risk Factors",
            index=10,
            text="Manufacturing concentration in Asia creates supply-chain risks.",
        )
        self.msft_cloud = _make_retrieved(
            ticker="MSFT",
            company_name="Microsoft Corporation",
            year=2026,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=1,
            text="Intelligent Cloud growth is driven by Azure.",
        )
        self.googl_cloud = _make_retrieved(
            ticker="GOOGL",
            company_name="Alphabet Inc.",
            year=2026,
            section_id=SectionID.ITEM_1,
            section_name="Business",
            index=5,
            text="Google Cloud delivers enterprise infrastructure and AI tools.",
        )

    def test_fundamental_query_runs_research_and_synthesis_only(self) -> None:
        retriever = _FakeRetriever({"AAPL": [self.aapl_sales]})
        research_llm = _FakeResearchLLM(
            LLMResearchDraft(
                draft_answer="Apple net sales were $416.2B in 2025.",
                claims=[
                    LLMClaimDraft(
                        statement="Apple net sales were $416.2B in fiscal 2025.",
                        cited_chunk_ids=[self.aapl_sales.chunk.id],
                    )
                ],
            )
        )
        risk_llm = _FakeRiskLLM(LLMRiskDraft(risk_summary="unused"))
        synthesis_llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer="Apple reported $416.2B in fiscal 2025 net sales.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Apple reported $416.2B in fiscal 2025 net sales.",
                        cited_chunk_ids=[self.aapl_sales.chunk.id],
                    )
                ],
            )
        )

        pipeline = FinSightPipeline(
            router=Router(),
            research_agent=ResearchAgent(retriever=retriever, llm_client=research_llm),
            risk_agent=RiskAgent(retriever=retriever, llm_client=risk_llm),
            synthesis_agent=SynthesisAgent(llm_client=synthesis_llm),
        )

        result = pipeline.run("What was Apple's net sales in 2025?")
        self.assertEqual(result.status, "completed")
        self.assertIsNotNone(result.research_result)
        self.assertIsNone(result.risk_result)
        self.assertIsNotNone(result.synthesis_result)
        self.assertEqual(research_llm.call_count, 1)
        self.assertEqual(risk_llm.call_count, 0)
        self.assertEqual(synthesis_llm.call_count, 1)
        self.assertEqual(result.total_usage.total_tokens, 360)
        self.assertGreater(result.confidence_score or 0.0, 0.8)

    def test_risk_query_runs_risk_and_synthesis_only(self) -> None:
        retriever = _FakeRetriever({"AAPL": [self.aapl_risk]})
        research_llm = _FakeResearchLLM(LLMResearchDraft(draft_answer="unused"))
        risk_llm = _FakeRiskLLM(
            LLMRiskDraft(
                risk_summary="Apple faces Asian supply-chain concentration risk.",
                material_risks=[
                    LLMRiskItemDraft(
                        company_ticker="AAPL",
                        title="Supply Chain Concentration",
                        category=RiskCategory.SUPPLY_CHAIN,
                        summary="Manufacturing concentration in Asia.",
                        disclosure_framing="Disclosed qualitative risk.",
                        supporting_quotes=[self.aapl_risk.chunk.text],
                        cited_chunk_ids=[self.aapl_risk.chunk.id],
                    )
                ],
            )
        )
        synthesis_llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer="Apple discloses supply-chain concentration risks in Asia.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Apple discloses supply-chain concentration risks in Asia.",
                        cited_chunk_ids=[self.aapl_risk.chunk.id],
                    )
                ],
            )
        )

        pipeline = FinSightPipeline(
            research_agent=ResearchAgent(retriever=retriever, llm_client=research_llm),
            risk_agent=RiskAgent(retriever=retriever, llm_client=risk_llm),
            synthesis_agent=SynthesisAgent(llm_client=synthesis_llm),
        )

        result = pipeline.run("What are Apple's supply-chain risks?")
        self.assertEqual(result.status, "completed")
        self.assertIsNone(result.research_result)
        self.assertIsNotNone(result.risk_result)
        self.assertEqual(research_llm.call_count, 0)
        self.assertEqual(risk_llm.call_count, 1)
        self.assertEqual(synthesis_llm.call_count, 1)
        self.assertEqual(result.total_usage.total_tokens, 390)

    def test_mixed_query_runs_research_risk_and_synthesis(self) -> None:
        retriever = _FakeRetriever({"AAPL": [self.aapl_sales, self.aapl_risk]})
        research_llm = _FakeResearchLLM(
            LLMResearchDraft(
                draft_answer="Apple net sales were $416.2B.",
                claims=[
                    LLMClaimDraft(
                        statement="Apple net sales were $416.2B.",
                        cited_chunk_ids=[self.aapl_sales.chunk.id],
                    )
                ],
            )
        )
        risk_llm = _FakeRiskLLM(
            LLMRiskDraft(
                risk_summary="Apple faces Asian supply-chain risk.",
                material_risks=[
                    LLMRiskItemDraft(
                        company_ticker="AAPL",
                        title="Supply Chain Risk",
                        category=RiskCategory.SUPPLY_CHAIN,
                        summary="Asian manufacturing concentration.",
                        disclosure_framing="Qualitative risk disclosure.",
                        supporting_quotes=[self.aapl_risk.chunk.text],
                        cited_chunk_ids=[self.aapl_risk.chunk.id],
                    )
                ],
            )
        )
        synthesis_llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer="Apple had $416.2B in net sales alongside Asian supply-chain risks.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Apple had $416.2B in net sales.",
                        cited_chunk_ids=[self.aapl_sales.chunk.id],
                    ),
                    LLMSynthesisClaimDraft(
                        statement="Apple faces Asian supply-chain risks.",
                        cited_chunk_ids=[self.aapl_risk.chunk.id],
                    ),
                ],
            )
        )

        pipeline = FinSightPipeline(
            research_agent=ResearchAgent(retriever=retriever, llm_client=research_llm),
            risk_agent=RiskAgent(retriever=retriever, llm_client=risk_llm),
            synthesis_agent=SynthesisAgent(llm_client=synthesis_llm),
        )

        result = pipeline.run(
            "What were Apple's 2025 net sales and main supply-chain risks?"
        )
        self.assertEqual(
            result.routing_decision.agents,
            [AgentType.RESEARCH, AgentType.RISK, AgentType.SYNTHESIS],
        )
        self.assertEqual(research_llm.call_count, 1)
        self.assertEqual(risk_llm.call_count, 1)
        self.assertEqual(synthesis_llm.call_count, 1)
        self.assertEqual(result.total_usage.total_tokens, 540)
        self.assertEqual(len(result.synthesis_result.citations), 2)

    def test_comparison_with_explicit_filters(self) -> None:
        retriever = _FakeRetriever(
            {"MSFT": [self.msft_cloud], "GOOGL": [self.googl_cloud]}
        )
        research_llm = _FakeResearchLLM(
            LLMResearchDraft(
                draft_answer="Microsoft relies on Azure; Google offers Google Cloud.",
                claims=[
                    LLMClaimDraft(
                        statement="Microsoft Intelligent Cloud is driven by Azure.",
                        cited_chunk_ids=[self.msft_cloud.chunk.id],
                    ),
                    LLMClaimDraft(
                        statement="Google Cloud offers enterprise AI tools.",
                        cited_chunk_ids=[self.googl_cloud.chunk.id],
                    ),
                ],
            )
        )
        risk_llm = _FakeRiskLLM(LLMRiskDraft(risk_summary="unused"))
        synthesis_llm = _FakeSynthesisLLM(
            LLMSynthesisDraft(
                final_answer="Microsoft and Google compete in enterprise cloud via Azure and Google Cloud.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Microsoft Intelligent Cloud is driven by Azure.",
                        cited_chunk_ids=[self.msft_cloud.chunk.id],
                    ),
                    LLMSynthesisClaimDraft(
                        statement="Google Cloud offers enterprise AI tools.",
                        cited_chunk_ids=[self.googl_cloud.chunk.id],
                    ),
                ],
            )
        )

        pipeline = FinSightPipeline(
            research_agent=ResearchAgent(retriever=retriever, llm_client=research_llm),
            risk_agent=RiskAgent(retriever=retriever, llm_client=risk_llm),
            synthesis_agent=SynthesisAgent(llm_client=synthesis_llm),
        )

        result = pipeline.run(
            "Compare their cloud businesses",
            company_filters=["MSFT", "GOOG"],
        )
        self.assertEqual(
            result.routing_decision.companies,
            [CompanyTicker.MSFT, CompanyTicker.GOOGL],
        )
        self.assertEqual(len(retriever.calls), 2)
        self.assertEqual(result.status, "completed")
        self.assertEqual(len(result.synthesis_result.citations), 2)

    def test_clarification_short_circuits_pipeline(self) -> None:
        retriever = _FakeRetriever({})
        research_llm = _FakeResearchLLM(LLMResearchDraft(draft_answer="unused"))
        risk_llm = _FakeRiskLLM(LLMRiskDraft(risk_summary="unused"))
        synthesis_llm = _FakeSynthesisLLM(LLMSynthesisDraft(final_answer="unused"))

        pipeline = FinSightPipeline(
            research_agent=ResearchAgent(retriever=retriever, llm_client=research_llm),
            risk_agent=RiskAgent(retriever=retriever, llm_client=risk_llm),
            synthesis_agent=SynthesisAgent(llm_client=synthesis_llm),
        )

        result = pipeline.run("What was net sales in 2025?")
        self.assertEqual(result.status, "needs_clarification")
        self.assertIsNone(result.final_answer)
        self.assertIsNone(result.confidence_score)
        self.assertIsNotNone(result.clarification_reason)
        self.assertEqual(retriever.calls, [])
        self.assertEqual(research_llm.call_count, 0)
        self.assertEqual(risk_llm.call_count, 0)
        self.assertEqual(synthesis_llm.call_count, 0)
        self.assertEqual(result.total_usage.total_tokens, 0)

    def test_from_retriever_wires_byok_config(self) -> None:
        retriever = _FakeRetriever({})
        with patch("src.agents.llm.OpenAI") as mock_openai:
            pipeline = FinSightPipeline.from_retriever(
                retriever,
                api_key="byok-key",
                base_url="https://api.groq.com/openai/v1",
                model="llama-3.3-70b-versatile",
            )
            self.assertIsInstance(pipeline, FinSightPipeline)
            self.assertEqual(mock_openai.call_count, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
