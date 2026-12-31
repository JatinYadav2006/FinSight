"""
Verification tests for FinSight Gate 6B Research Agent.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from src.agents.research import (
    LLMClaimDraft,
    LLMGenerationResult,
    LLMResearchDraft,
    LLMUsage,
    OpenAIResearchLLM,
    ResearchAgent,
)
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
    char_start: int = 100,
    char_end: int = 350,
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
        token_count=42,
        chunk_index=index,
        total_chunks=10,
    )
    return RetrievedChunk(
        chunk=chunk,
        dense_similarity_score=0.84,
        dense_rank=rrf_rank,
        bm25_score=12.5,
        bm25_rank=rrf_rank,
        rrf_score=0.032,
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
            all_items = [
                item
                for items in self._chunks_by_ticker.values()
                for item in items
            ]
            return all_items[:top_k]
        return list(self._chunks_by_ticker.get(company_ticker, []))[:top_k]


class _FakeLLMClient:
    def __init__(self, draft: LLMResearchDraft, model_name: str = "fake-gpt-4o-mini") -> None:
        self._draft = draft
        self._model_name = model_name
        self.calls: list[tuple[str, str]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGenerationResult:
        self.calls.append((system_prompt, user_prompt))
        return LLMGenerationResult(
            draft=self._draft,
            model_name=self._model_name,
            usage=LLMUsage(prompt_tokens=150, completion_tokens=60, total_tokens=210),
        )


class TestResearchAgentGate6B(unittest.TestCase):
    def setUp(self) -> None:
        self.router = Router()

    def test_single_company_fundamental_preserves_provenance_and_citations(self) -> None:
        aapl_chunk = _make_retrieved_chunk(
            ticker="AAPL",
            company_name="Apple Inc.",
            year=2025,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=3,
            text="Total net sales increased 6% to $416.2 billion in fiscal 2025.",
            char_start=1200,
            char_end=1261,
        )
        retriever = _FakeHybridRetriever({"AAPL": [aapl_chunk]})
        llm = _FakeLLMClient(
            LLMResearchDraft(
                draft_answer="Apple reported total net sales of $416.2 billion in fiscal 2025.",
                claims=[
                    LLMClaimDraft(
                        statement="Apple's total net sales increased 6% to $416.2 billion in fiscal 2025.",
                        cited_chunk_ids=["AAPL_2025_Item_7_003"],
                        supporting_quote="Total net sales increased 6% to $416.2 billion in fiscal 2025.",
                    )
                ],
            )
        )

        decision = self.router.route("What was Apple's net sales in 2025?")
        agent = ResearchAgent(retriever=retriever, llm_client=llm, default_top_k=8)
        result = agent.run(decision)

        self.assertEqual(retriever.calls, [("What was Apple's net sales in 2025?", 8, "AAPL")])
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(result.query_type, QueryType.FUNDAMENTAL)
        self.assertEqual(result.companies, [CompanyTicker.AAPL])
        self.assertFalse(result.insufficient_evidence)
        self.assertEqual(result.ungrounded_claim_count, 0)
        self.assertEqual(result.invalid_citations_removed, [])
        self.assertEqual(len(result.claims), 1)

        citation = result.claims[0].citations[0]
        self.assertEqual(citation.chunk_id, "AAPL_2025_Item_7_003")
        self.assertEqual(citation.company_ticker, "AAPL")
        self.assertEqual(citation.company_name, "Apple Inc.")
        self.assertEqual(citation.filing_year, 2025)
        self.assertEqual(citation.section_id, SectionID.ITEM_7)
        self.assertEqual(citation.char_start, 1200)
        self.assertEqual(citation.char_end, 1261)
        self.assertEqual(result.usage.total_tokens, 210)

    def test_sentiment_query_uses_sentiment_prompt_guidance(self) -> None:
        meta_chunk = _make_retrieved_chunk(
            ticker="META",
            company_name="Meta Platforms, Inc.",
            year=2026,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=12,
            text="We expect continued AI infrastructure investment to support engagement growth.",
        )
        retriever = _FakeHybridRetriever({"META": [meta_chunk]})
        llm = _FakeLLMClient(
            LLMResearchDraft(
                draft_answer="Meta management expects continued AI infrastructure investment.",
                claims=[
                    LLMClaimDraft(
                        statement="Meta expects AI infrastructure investment to support engagement growth.",
                        cited_chunk_ids=["META_2026_Item_7_012"],
                    )
                ],
            )
        )

        decision = self.router.route("What is Meta's outlook for AI adoption?")
        result = ResearchAgent(retriever=retriever, llm_client=llm).run(decision)

        self.assertEqual(result.query_type, QueryType.SENTIMENT)
        self.assertIn("Sentiment / Outlook", llm.calls[0][0])
        self.assertEqual(retriever.calls[0][2], "META")
        self.assertTrue(result.claims[0].is_grounded)

    def test_comparison_query_runs_per_company_retrieval_separately(self) -> None:
        msft_chunk = _make_retrieved_chunk(
            ticker="MSFT",
            company_name="Microsoft Corporation",
            year=2026,
            section_id=SectionID.ITEM_7,
            section_name="Management's Discussion and Analysis",
            index=1,
            text="Intelligent Cloud revenue grew driven by Azure and other cloud services.",
        )
        googl_chunk = _make_retrieved_chunk(
            ticker="GOOGL",
            company_name="Alphabet Inc.",
            year=2026,
            section_id=SectionID.ITEM_1,
            section_name="Business",
            index=7,
            text="Google Cloud provides enterprise infrastructure and AI platform services.",
        )
        retriever = _FakeHybridRetriever({"MSFT": [msft_chunk], "GOOGL": [googl_chunk]})
        llm = _FakeLLMClient(
            LLMResearchDraft(
                draft_answer="Microsoft's cloud growth is driven by Azure, while Alphabet focuses on Google Cloud enterprise AI services.",
                claims=[
                    LLMClaimDraft(
                        statement="Microsoft Intelligent Cloud growth is driven by Azure.",
                        cited_chunk_ids=["MSFT_2026_Item_7_001"],
                    ),
                    LLMClaimDraft(
                        statement="Google Cloud provides enterprise infrastructure and AI services.",
                        cited_chunk_ids=["GOOGL_2026_Item_1_007"],
                    ),
                ],
            )
        )

        query = "Compare Microsoft and Google's cloud businesses."
        decision = self.router.route(query)
        result = ResearchAgent(retriever=retriever, llm_client=llm).run(decision, top_k=5)

        self.assertEqual(
            retriever.calls,
            [
                (query, 5, "MSFT"),
                (query, 5, "GOOGL"),
            ],
        )
        self.assertEqual(len(result.evidence_by_company[CompanyTicker.MSFT]), 1)
        self.assertEqual(len(result.evidence_by_company[CompanyTicker.GOOGL]), 1)
        self.assertEqual(result.missing_companies, [])
        self.assertIn("=== MSFT ===", llm.calls[0][1])
        self.assertIn("=== GOOGL ===", llm.calls[0][1])

    def test_invalid_and_ungrounded_citations_are_filtered_and_flagged(self) -> None:
        nvda_chunk = _make_retrieved_chunk(
            ticker="NVDA",
            company_name="NVIDIA Corporation",
            year=2026,
            section_id=SectionID.ITEM_1,
            section_name="Business",
            index=9,
            text="Data Center architecture accelerates AI training and inference workloads.",
        )
        retriever = _FakeHybridRetriever({"NVDA": [nvda_chunk]})
        llm = _FakeLLMClient(
            LLMResearchDraft(
                draft_answer="NVIDIA accelerates AI workloads.",
                claims=[
                    LLMClaimDraft(
                        statement="NVIDIA accelerates AI training and inference workloads.",
                        cited_chunk_ids=["NVDA_2026_Item_1_009", "FAKE_2026_Item_1_999"],
                    ),
                    LLMClaimDraft(
                        statement="Unsupported claim with only hallucinated citation.",
                        cited_chunk_ids=["NVDA_2026_Item_7_888"],
                    ),
                ],
            )
        )

        decision = self.router.route("What are NVIDIA's main AI businesses?")
        result = ResearchAgent(retriever=retriever, llm_client=llm).run(decision)

        self.assertEqual(
            result.invalid_citations_removed,
            ["FAKE_2026_Item_1_999", "NVDA_2026_Item_7_888"],
        )
        self.assertEqual(result.ungrounded_claim_count, 1)
        self.assertTrue(result.claims[0].is_grounded)
        self.assertEqual(result.claims[0].dropped_invalid_chunk_ids, ["FAKE_2026_Item_1_999"])
        self.assertFalse(result.claims[1].is_grounded)
        self.assertEqual(result.claims[1].citations, [])

    def test_empty_retrieval_short_circuits_without_calling_llm(self) -> None:
        retriever = _FakeHybridRetriever({"AAPL": []})
        llm = _FakeLLMClient(
            LLMResearchDraft(draft_answer="Should not be used", claims=[])
        )

        decision = self.router.route("What was Apple's net sales in 2025?")
        result = ResearchAgent(retriever=retriever, llm_client=llm).run(decision)

        self.assertEqual(llm.calls, [])
        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.missing_companies, [CompanyTicker.AAPL])
        self.assertEqual(result.claims, [])
        self.assertEqual(result.model_name, "none")

    def test_partial_comparison_retrieval_flags_missing_company(self) -> None:
        msft_chunk = _make_retrieved_chunk(
            ticker="MSFT",
            company_name="Microsoft Corporation",
            year=2026,
            section_id=SectionID.ITEM_1,
            section_name="Business",
            index=0,
            text="Microsoft invests in cloud and AI infrastructure.",
        )
        retriever = _FakeHybridRetriever({"MSFT": [msft_chunk], "GOOGL": []})
        llm = _FakeLLMClient(
            LLMResearchDraft(
                draft_answer="Evidence retrieved only for Microsoft.",
                claims=[
                    LLMClaimDraft(
                        statement="Microsoft invests in cloud and AI infrastructure.",
                        cited_chunk_ids=["MSFT_2026_Item_1_000"],
                    )
                ],
                insufficient_evidence=False,
            )
        )

        decision = self.router.route("Compare Microsoft and Google's AI strategies")
        result = ResearchAgent(retriever=retriever, llm_client=llm).run(decision)

        self.assertEqual(result.missing_companies, [CompanyTicker.GOOGL])
        self.assertTrue(result.insufficient_evidence)
        self.assertTrue(any("GOOGL" in item for item in result.limitations))

    def test_rejects_clarification_required_and_non_research_routes(self) -> None:
        retriever = _FakeHybridRetriever({})
        llm = _FakeLLMClient(LLMResearchDraft(draft_answer="unused", claims=[]))
        agent = ResearchAgent(retriever=retriever, llm_client=llm)

        clarify_decision = self.router.route("What were net sales in 2025?")
        with self.assertRaises(ValueError):
            agent.run(clarify_decision)

        risk_decision = self.router.route("What are NVIDIA's main risk factors?")
        self.assertNotIn(AgentType.RESEARCH, risk_decision.agents)
        with self.assertRaises(ValueError):
            agent.run(risk_decision)

        self.assertEqual(retriever.calls, [])
        self.assertEqual(llm.calls, [])

    def test_openai_llm_requires_api_key_without_base_url(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                OpenAIResearchLLM()


if __name__ == "__main__":
    unittest.main(verbosity=2)
