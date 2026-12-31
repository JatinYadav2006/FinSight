"""
Verification tests for FinSight API schemas and FinSightService layer.

Note: `fastapi` is not installed in the current venv, so HTTP route wiring
in `src/api/app.py` is tested once `fastapi` is installed; these tests verify
the full Pydantic contract, BYOK isolation, and async evaluation lifecycle.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from pydantic import ValidationError

from src.agents.llm import LLMUsage
from src.agents.pipeline import FinSightPipeline
from src.agents.research import (
    LLMClaimDraft,
    LLMGenerationResult,
    LLMResearchDraft,
    ResearchAgent,
)
from src.agents.risk import LLMRiskDraft, RiskAgent
from src.agents.router import Router
from src.agents.synthesis import (
    LLMSynthesisClaimDraft,
    LLMSynthesisDraft,
    SynthesisAgent,
    SynthesisGenerationResult,
)
from src.api.schemas import QueryRequest
from src.api.service import FinSightService
from src.models import Chunk, RetrievedChunk, SectionID


class _FakeRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, str | None]] = []
        self._chunk = RetrievedChunk(
            chunk=Chunk(
                id="AAPL_2025_Item_8_001",
                company_ticker="AAPL",
                company_name="Apple Inc.",
                filing_year=2025,
                filing_type="10-K",
                section_id=SectionID.ITEM_8,
                section_name="Financial Statements",
                text="Total net sales were 416,161 million in fiscal 2025.",
                char_start=0,
                char_end=53,
                token_count=15,
                chunk_index=1,
                total_chunks=10,
            ),
            dense_similarity_score=0.9,
            dense_rank=1,
            bm25_score=11.0,
            bm25_rank=1,
            rrf_score=0.032,
            rrf_rank=1,
        )

    def search(
        self,
        query: str,
        top_k: int = 8,
        company_ticker: str | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, top_k, company_ticker))
        if company_ticker == "AAPL":
            return [self._chunk]
        return []


class _FakeResearchLLM:
    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMGenerationResult:
        return LLMGenerationResult(
            draft=LLMResearchDraft(
                draft_answer="Apple total net sales were $416,161 million in fiscal 2025.",
                claims=[
                    LLMClaimDraft(
                        statement="Apple total net sales were 416,161 million in fiscal 2025.",
                        cited_chunk_ids=["AAPL_2025_Item_8_001"],
                    )
                ],
            ),
            model_name="fake-research",
            usage=LLMUsage(prompt_tokens=100, completion_tokens=30, total_tokens=130),
        )


class _FakeRiskLLM:
    def generate(self, *, system_prompt: str, user_prompt: str):
        raise AssertionError("RiskAgent should not be invoked for fundamental query.")


class _FakeSynthesisLLM:
    def generate(
        self, *, system_prompt: str, user_prompt: str
    ) -> SynthesisGenerationResult:
        return SynthesisGenerationResult(
            draft=LLMSynthesisDraft(
                final_answer="Apple total net sales were $416,161 million in fiscal 2025.",
                claims=[
                    LLMSynthesisClaimDraft(
                        statement="Apple total net sales were 416,161 million in fiscal 2025.",
                        cited_chunk_ids=["AAPL_2025_Item_8_001"],
                    )
                ],
            ),
            model_name="fake-synthesis",
            usage=LLMUsage(prompt_tokens=120, completion_tokens=40, total_tokens=160),
        )


class TestFinSightAPIService(unittest.TestCase):
    def setUp(self) -> None:
        self.captured_keys: list[str | None] = []
        self.retriever = _FakeRetriever()

        def factory(request: QueryRequest, retriever) -> FinSightPipeline:
            self.captured_keys.append(request.llm_api_key)
            return FinSightPipeline(
                router=Router(),
                research_agent=ResearchAgent(
                    retriever=retriever,
                    llm_client=_FakeResearchLLM(),
                ),
                risk_agent=RiskAgent(
                    retriever=retriever,
                    llm_client=_FakeRiskLLM(),
                ),
                synthesis_agent=SynthesisAgent(llm_client=_FakeSynthesisLLM()),
            )

        self.service = FinSightService(
            retriever=self.retriever,
            pipeline_factory=factory,
        )

    def tearDown(self) -> None:
        self.service.close()

    def test_health_and_companies_read_pinned_manifest(self) -> None:
        health = self.service.health()
        self.assertEqual(health.status, "ok")
        self.assertEqual(health.corpus_chunks, 1026)

        companies = self.service.list_companies()
        self.assertEqual(companies.total_chunks, 1026)
        self.assertEqual(len(companies.companies), 5)
        self.assertEqual(
            [c.ticker.value for c in companies.companies],
            ["AAPL", "MSFT", "NVDA", "GOOGL", "META"],
        )

    def test_answer_query_byok_isolation_and_async_evaluation(self) -> None:
        req = QueryRequest(
            query="What was Apple's net sales in 2025?",
            llm_api_key="super-secret-byok-key",
            run_evaluation=True,
        )
        self.assertNotIn("super-secret-byok-key", repr(req))

        resp = self.service.answer_query(req)
        self.assertEqual(self.captured_keys, ["super-secret-byok-key"])
        self.assertEqual(resp.status, "completed")
        self.assertEqual(resp.evaluation_status, "pending")
        self.assertNotIn("super-secret-byok-key", resp.model_dump_json())

        # Wait briefly for background evaluation future to complete.
        self.service._eval_futures[resp.request_id].result(timeout=5)
        eval_resp = self.service.get_evaluation(resp.request_id)
        self.assertEqual(eval_resp.status, "completed")
        self.assertIsNotNone(eval_resp.report)
        self.assertEqual(eval_resp.report.overall_hallucination_rate, 0.0)

    def test_clarification_skips_evaluation_and_retrieval(self) -> None:
        req = QueryRequest(query="What were net sales in 2025?", run_evaluation=True)
        resp = self.service.answer_query(req)

        self.assertEqual(resp.status, "needs_clarification")
        self.assertEqual(resp.evaluation_status, "skipped")
        self.assertEqual(self.retriever.calls, [])
        self.assertEqual(
            self.service.get_evaluation(resp.request_id).status,
            "not_found",
        )

    def test_invalid_query_request_and_unknown_evaluation(self) -> None:
        with self.assertRaises(ValidationError):
            QueryRequest(query="")

        self.assertEqual(
            self.service.get_evaluation("does-not-exist").status,
            "not_found",
        )

    def test_warmup_and_fastapi_lifespan_flag(self) -> None:
        from unittest.mock import MagicMock

        from fastapi.testclient import TestClient

        from src.api.app import create_app

        mock_service = MagicMock(spec=FinSightService)
        with TestClient(create_app(service=mock_service, warmup_on_startup=False)):
            mock_service.warmup.assert_not_called()
        mock_service.close.assert_called_once()

        mock_service_warm = MagicMock(spec=FinSightService)
        with TestClient(create_app(service=mock_service_warm, warmup_on_startup=True)):
            mock_service_warm.warmup.assert_called_once()
        mock_service_warm.close.assert_called_once()

    def test_dense_chunk_from_chroma_preserves_token_count(self) -> None:
        from src.retrieval.dense import DenseRetriever

        chunk = DenseRetriever._chunk_from_chroma(
            chunk_id="AAPL_2025_Item_8_001",
            document="Total net sales 416,161",
            metadata={
                "company_ticker": "AAPL",
                "company_name": "Apple Inc.",
                "filing_year": 2025,
                "filing_type": "10-K",
                "section_id": "Item_8",
                "section_name": "Financial Statements",
                "char_start": 0,
                "char_end": 23,
                "token_count": 312,
                "chunk_index": 1,
                "total_chunks": 10,
            },
        )
        self.assertEqual(chunk.token_count, 312)


if __name__ == "__main__":
    unittest.main(verbosity=2)
