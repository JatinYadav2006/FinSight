"""
Verification tests for FinSight 30-question benchmark, corpus manifest, and
NaiveDenseRAG baseline.
"""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from benchmark.manifest import (
    DEFAULT_MANIFEST_PATH,
    build_corpus_manifest,
    load_corpus_manifest,
    save_corpus_manifest,
    verify_corpus_manifest,
)
from benchmark.questions import BENCHMARK_QUESTIONS, BenchmarkCategory
from benchmark.runner import (
    compute_key_fact_recall,
    format_markdown_tables,
    run_benchmark,
    save_benchmark_outputs,
)
from src.agents.common import Citation, CitedClaim, EvidenceChunk
from src.agents.llm import LLMUsage
from src.agents.pipeline import PipelineResult, PipelineTiming
from src.agents.research import (
    LLMClaimDraft,
    LLMGenerationResult,
    LLMResearchDraft,
    ResearchResult,
)
from src.agents.router import CompanyTicker, Router
from src.agents.synthesis import ConfidenceBreakdown, SynthesisResult
from src.evaluation.baseline import NaiveDenseRAG
from src.models import Chunk, SectionID
from src.retrieval.dense import DenseResult


def _make_chunk(
    *,
    ticker: str,
    company_name: str,
    year: int,
    section_id: SectionID,
    index: int,
    text: str,
) -> Chunk:
    return Chunk(
        id=f"{ticker}_{year}_{section_id.value}_{index:03d}",
        company_ticker=ticker,
        company_name=company_name,
        filing_year=year,
        filing_type="10-K",
        section_id=section_id,
        section_name="Management's Discussion and Analysis",
        text=text,
        char_start=100,
        char_end=100 + len(text),
        token_count=30,
        chunk_index=index,
        total_chunks=10,
    )


class _FakeDenseRetriever:
    def __init__(self, results: list[DenseResult]) -> None:
        self._results = results
        self.calls: list[tuple[str, int, str | None]] = []

    def search(
        self,
        query: str,
        top_k: int = 15,
        company_ticker: str | None = None,
    ) -> list[DenseResult]:
        self.calls.append((query, top_k, company_ticker))
        return self._results[:top_k]


class _FakeNaiveLLM:
    def __init__(self, draft: LLMResearchDraft) -> None:
        self._draft = draft

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMGenerationResult:
        return LLMGenerationResult(
            draft=self._draft,
            model_name="fake-naive-llm",
            usage=LLMUsage(prompt_tokens=90, completion_tokens=40, total_tokens=130),
        )


class _FakePipelineRunner:
    def __init__(self, chunk_by_ticker: dict[str, Chunk]) -> None:
        self._chunks = chunk_by_ticker
        self._router = Router()

    def run(self, query: str) -> PipelineResult:
        decision = self._router.route(query)
        evidence = []
        citations = []
        for company in decision.companies:
            ch = self._chunks[company.value]
            ev = EvidenceChunk(
                chunk_id=ch.id,
                company_ticker=ch.company_ticker,
                company_name=ch.company_name,
                filing_year=ch.filing_year,
                filing_type=ch.filing_type,
                section_id=ch.section_id,
                section_name=ch.section_name,
                text=ch.text,
                char_start=ch.char_start,
                char_end=ch.char_end,
                dense_similarity_score=0.88,
                dense_rank=1,
                bm25_score=10.0,
                bm25_rank=1,
                rrf_score=0.032,
                rrf_rank=1,
            )
            evidence.append(ev)
            citations.append(
                Citation(
                    chunk_id=ch.id,
                    company_ticker=ch.company_ticker,
                    company_name=ch.company_name,
                    filing_year=ch.filing_year,
                    filing_type=ch.filing_type,
                    section_id=ch.section_id,
                    section_name=ch.section_name,
                    char_start=ch.char_start,
                    char_end=ch.char_end,
                )
            )
        combined_text = " ".join(e.text for e in evidence)
        research = ResearchResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=decision.companies,
            draft_answer=combined_text,
            retrieved_chunks=evidence,
            model_name="fake-fs",
            retrieval_ms=15.0,
            generation_ms=100.0,
        )
        synthesis = SynthesisResult(
            query=decision.query,
            query_type=decision.query_type,
            companies=decision.companies,
            final_answer=combined_text,
            claims=[
                CitedClaim(
                    statement=combined_text,
                    citations=citations,
                    is_grounded=True,
                )
            ],
            citations=citations,
            confidence_score=0.95,
            confidence_breakdown=ConfidenceBreakdown(
                citation_accuracy=1.0,
                retrieval_relevance=0.88,
                hallucination_rate=0.0,
                confidence=0.95,
            ),
            model_name="fake-fs",
            generation_ms=80.0,
        )
        return PipelineResult(
            query=decision.query,
            status="completed",
            routing_decision=decision,
            research_result=research,
            synthesis_result=synthesis,
            final_answer=combined_text,
            confidence_score=0.95,
            timing=PipelineTiming(
                routing_ms=1.0,
                retrieval_ms=15.0,
                generation_ms=180.0,
                total_ms=196.0,
            ),
            total_usage=LLMUsage(prompt_tokens=200, completion_tokens=80, total_tokens=280),
        )


class TestBenchmarkSuite(unittest.TestCase):
    def test_30_question_dataset_invariants_and_router_alignment(self) -> None:
        self.assertEqual(len(BENCHMARK_QUESTIONS), 30)
        ids = [q.id for q in BENCHMARK_QUESTIONS]
        self.assertEqual(len(set(ids)), 30)

        counts = Counter(q.category for q in BENCHMARK_QUESTIONS)
        self.assertEqual(counts[BenchmarkCategory.FUNDAMENTAL], 5)
        self.assertEqual(counts[BenchmarkCategory.RISK], 5)
        self.assertEqual(counts[BenchmarkCategory.PROFITABILITY], 4)
        self.assertEqual(counts[BenchmarkCategory.OUTLOOK], 4)
        self.assertEqual(counts[BenchmarkCategory.COMPETITIVE], 4)
        self.assertEqual(counts[BenchmarkCategory.CROSS_COMPANY], 8)

        router = Router()
        for q in BENCHMARK_QUESTIONS:
            self.assertTrue(q.reference_answer.strip())
            self.assertTrue(q.expected_key_facts)
            self.assertTrue(q.verified_chunk_ids)
            decision = router.route(q.query)
            self.assertFalse(decision.needs_clarification, msg=f"Clarification on {q.id}")
            self.assertEqual(
                set(decision.companies),
                set(q.expected_companies),
                msg=f"Company mismatch on {q.id}",
            )

    def test_pinned_manifest_exists_and_detects_corpus_drift(self) -> None:
        pinned = load_corpus_manifest(DEFAULT_MANIFEST_PATH)
        self.assertEqual(pinned.total_chunks, 1026)
        self.assertEqual(
            set(pinned.companies.keys()),
            {"AAPL", "MSFT", "NVDA", "GOOGL", "META"},
        )

        sample_chunks = [
            _make_chunk(
                ticker="AAPL",
                company_name="Apple Inc.",
                year=2025,
                section_id=SectionID.ITEM_8,
                index=1,
                text="Total net sales 416,161",
            )
        ]
        manifest = build_corpus_manifest(sample_chunks)
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path = Path(tmpdir) / "manifest.json"
            save_corpus_manifest(manifest, manifest_path)
            verified = verify_corpus_manifest(sample_chunks, manifest_path)
            self.assertEqual(verified.total_chunks, 1)

            drifted = [
                _make_chunk(
                    ticker="AAPL",
                    company_name="Apple Inc.",
                    year=2025,
                    section_id=SectionID.ITEM_8,
                    index=1,
                    text="Total net sales 999,999",
                )
            ]
            with self.assertRaises(ValueError):
                verify_corpus_manifest(drifted, manifest_path)

    def test_key_fact_recall_normalizes_punctuation_and_apostrophes(self) -> None:
        text = "Operating margin was 32 % and we outpace Moore\u2019s Law."
        recall = compute_key_fact_recall(text, ["32%", "Moore's Law"])
        self.assertEqual(recall, 1.0)

    def test_naive_dense_rag_runs_unfiltered_and_filters_invalid_citations(self) -> None:
        msft = _make_chunk(
            ticker="MSFT",
            company_name="Microsoft Corporation",
            year=2026,
            section_id=SectionID.ITEM_7,
            index=1,
            text="Microsoft Cloud revenue increased 27% to $214.4 billion.",
        )
        dense = _FakeDenseRetriever(
            [DenseResult(chunk=msft, similarity_score=0.84, rank=1)]
        )
        llm = _FakeNaiveLLM(
            LLMResearchDraft(
                draft_answer="Microsoft Cloud revenue was $214.4 billion (up 27%).",
                claims=[
                    LLMClaimDraft(
                        statement="Microsoft Cloud revenue increased 27% to $214.4 billion.",
                        cited_chunk_ids=[msft.id, "FAKE_ID_1"],
                    )
                ],
            )
        )
        baseline = NaiveDenseRAG(dense_retriever=dense, llm_client=llm, top_k=8)
        result = baseline.run("What was Microsoft Cloud revenue?")

        self.assertEqual(dense.calls, [("What was Microsoft Cloud revenue?", 8, None)])
        self.assertEqual(result.invalid_citations_removed, ["FAKE_ID_1"])
        self.assertEqual(result.claims[0].citations[0].chunk_id, msft.id)

        syn = result.to_synthesis_result(
            expected_companies=[CompanyTicker.MSFT, CompanyTicker.GOOGL]
        )
        self.assertEqual(syn.missing_companies, [CompanyTicker.GOOGL])
        self.assertTrue(syn.insufficient_evidence)

    def test_benchmark_runner_and_markdown_table_generation(self) -> None:
        msft_chunk = _make_chunk(
            ticker="MSFT",
            company_name="Microsoft Corporation",
            year=2026,
            section_id=SectionID.ITEM_7,
            index=1,
            text="Microsoft Cloud revenue increased 27% to $214.4 billion and Azure grew 41% with total revenue 331,839.",
        )
        googl_chunk = _make_chunk(
            ticker="GOOGL",
            company_name="Alphabet Inc.",
            year=2026,
            section_id=SectionID.ITEM_7,
            index=13,
            text="Google Cloud revenues were 58,705 million, up 15.5 billion, with operating income 13,910.",
        )
        fs_runner = _FakePipelineRunner({"MSFT": msft_chunk, "GOOGL": googl_chunk})

        dense = _FakeDenseRetriever(
            [DenseResult(chunk=msft_chunk, similarity_score=0.82, rank=1)]
        )
        naive_llm = _FakeNaiveLLM(
            LLMResearchDraft(
                draft_answer="Microsoft Cloud revenue increased 27% to $214.4 billion and Azure grew 41%.",
                claims=[
                    LLMClaimDraft(
                        statement="Microsoft Cloud revenue increased 27% to $214.4 billion and Azure grew 41%.",
                        cited_chunk_ids=[msft_chunk.id],
                    )
                ],
            )
        )
        naive_runner = NaiveDenseRAG(dense_retriever=dense, llm_client=naive_llm, top_k=8)

        sample_questions = [BENCHMARK_QUESTIONS[1], BENCHMARK_QUESTIONS[22]]  # Q02, Q23
        report = run_benchmark(
            finsight=fs_runner,
            naive_rag=naive_runner,
            questions=sample_questions,
            corpus_sha256="test-sha",
        )

        self.assertEqual(report.question_count, 2)
        self.assertEqual(report.finsight_summary.full_company_coverage_rate, 1.0)
        self.assertLess(
            report.naive_rag_summary.mean_company_coverage,
            report.finsight_summary.mean_company_coverage,
        )

        markdown = format_markdown_tables(report)
        self.assertIn("Accuracy & Grounding Comparison", markdown)
        self.assertIn("Performance & Cost Comparison", markdown)
        self.assertIn("Category Breakdown", markdown)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path, md_path = save_benchmark_outputs(report, Path(tmpdir))
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
