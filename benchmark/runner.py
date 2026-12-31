"""
Quota-safe benchmark runner comparing FinSight (multi-agent + hybrid RRF)
against NaiveDenseRAG (global dense-only baseline) across the 30-question suite.

Supports:
- Incremental JSONL checkpointing per (question_id, system) pair
- Automatic resume (--resume, default) or clean restart (--fresh)
- Configurable pacing (--delay-seconds) and slice controls (--start-idx, --limit)
- Strict corpus manifest verification at startup (1,026 pinned chunks + SHA-256)
- p50/p95 latency, mean/total tokens, and category comparison tables
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from benchmark.manifest import DEFAULT_MANIFEST_PATH, verify_corpus_manifest
from benchmark.questions import BENCHMARK_QUESTIONS, BenchmarkCategory, BenchmarkQuestion
from src.agents.pipeline import FinSightPipeline, PipelineResult, load_chunks_from_chroma
from src.agents.router import CompanyTicker, QueryType
from src.evaluation.baseline import NaiveDenseRAG, NaiveRAGResult
from src.evaluation.evaluator import AnswerEvaluator, EvaluationReport


DEFAULT_RESULTS_DIR = Path("benchmark/results")
CHECKPOINT_FILENAME = "checkpoint.jsonl"
FAILURES_FILENAME = "failures.jsonl"


class PipelineRunnerProtocol(Protocol):
    def run(self, query: str) -> PipelineResult: ...


class NaiveRunnerProtocol(Protocol):
    def run(self, query: str) -> NaiveRAGResult: ...


class SystemQuestionScore(BaseModel):
    """Per-question evaluation summary for one system."""

    model_config = ConfigDict(frozen=True)

    system: str
    question_id: str
    category: BenchmarkCategory
    company_coverage: float
    key_fact_recall: float
    citation_accuracy: float
    overall_hallucination_rate: float
    numerical_hallucination_rate: float
    qualitative_hallucination_rate: float
    cross_company_hallucination_rate: float
    confidence_score: float
    total_latency_ms: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int
    approximate_cost_usd: float


class CheckpointRecord(BaseModel):
    """Atomic JSONL checkpoint record for one completed (question_id, system) run."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    system: Literal["finsight", "naive_rag"]
    status: Literal["completed"] = "completed"
    recorded_at_utc: str
    corpus_sha256: str
    model_name: str
    answer: str
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    missing_companies: list[str] = Field(default_factory=list)
    score: SystemQuestionScore


class FailureRecord(BaseModel):
    """Diagnostic record written when a call fails (never treated as completed)."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    system: Literal["finsight", "naive_rag"]
    recorded_at_utc: str
    error_type: str
    error_message: str


class SystemAggregateMetrics(BaseModel):
    """Aggregated accuracy and performance metrics for one system."""

    model_config = ConfigDict(frozen=True)

    system: str
    question_count: int
    mean_company_coverage: float
    full_company_coverage_rate: float
    mean_key_fact_recall: float
    mean_citation_accuracy: float
    mean_hallucination_rate: float
    mean_numerical_hallucination_rate: float
    mean_qualitative_hallucination_rate: float
    mean_cross_company_hallucination_rate: float
    mean_confidence_score: float
    mean_total_latency_ms: float
    p50_total_latency_ms: float = 0.0
    p95_total_latency_ms: float = 0.0
    mean_retrieval_latency_ms: float
    mean_generation_latency_ms: float
    mean_tokens_per_query: float
    total_tokens: int = 0
    total_approximate_cost_usd: float


class BenchmarkRunReport(BaseModel):
    """Complete benchmark comparison report."""

    model_config = ConfigDict(frozen=True)

    generated_at_utc: str
    corpus_sha256: str
    corpus_chunk_count: int = 0
    model_name: str = ""
    top_k: int = 8
    delay_seconds: float = 0.0
    max_retries: int = 3
    retry_base_delay: float = 1.0
    retry_max_delay: float = 30.0
    question_count: int
    completed_pairs: int = 0
    total_expected_pairs: int = 0
    run_flags: dict[str, object] = Field(default_factory=dict)
    finsight_summary: SystemAggregateMetrics
    naive_rag_summary: SystemAggregateMetrics
    category_summaries: dict[str, dict[str, SystemAggregateMetrics]] = Field(
        default_factory=dict
    )
    per_question_scores: list[SystemQuestionScore] = Field(default_factory=list)


def _normalize_for_fact_match(text: str) -> str:
    normalized = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    normalized = normalized.replace(",", "")
    normalized = re.sub(r"\s+%", "%", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def compute_key_fact_recall(answer: str, expected_key_facts: list[str]) -> float:
    """Measure fraction of verified key facts present in the generated answer."""
    if not expected_key_facts:
        return 1.0
    normalized_answer = _normalize_for_fact_match(answer)
    hits = 0
    for fact in expected_key_facts:
        if _normalize_for_fact_match(fact) in normalized_answer:
            hits += 1
    return round(hits / len(expected_key_facts), 4)


def compute_company_coverage(
    retrieved_tickers: set[str],
    expected_companies: list[CompanyTicker],
) -> float:
    """Measure fraction of expected companies represented in retrieved chunks."""
    if not expected_companies:
        return 1.0
    expected = {c.value for c in expected_companies}
    covered = len(expected & retrieved_tickers)
    return round(covered / len(expected), 4)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return round(ordered[lower] * (1.0 - weight) + ordered[upper] * weight, 2)


def _score_system_question(
    *,
    system: str,
    question: BenchmarkQuestion,
    answer: str,
    retrieved_tickers: set[str],
    report: EvaluationReport,
) -> SystemQuestionScore:
    return SystemQuestionScore(
        system=system,
        question_id=question.id,
        category=question.category,
        company_coverage=compute_company_coverage(
            retrieved_tickers, question.expected_companies
        ),
        key_fact_recall=compute_key_fact_recall(answer, question.expected_key_facts),
        citation_accuracy=report.citation_accuracy,
        overall_hallucination_rate=report.overall_hallucination_rate,
        numerical_hallucination_rate=report.hallucination_breakdown.numerical.hallucination_rate,
        qualitative_hallucination_rate=report.hallucination_breakdown.qualitative.hallucination_rate,
        cross_company_hallucination_rate=report.hallucination_breakdown.cross_company.hallucination_rate,
        confidence_score=report.confidence_score,
        total_latency_ms=report.performance.total_latency_ms,
        retrieval_latency_ms=report.performance.retrieval_latency_ms,
        generation_latency_ms=report.performance.generation_latency_ms,
        prompt_tokens=report.performance.prompt_tokens,
        completion_tokens=report.performance.completion_tokens,
        total_tokens=report.performance.total_tokens,
        approximate_cost_usd=report.performance.approximate_cost_usd,
    )


def aggregate_scores(
    system: str,
    scores: list[SystemQuestionScore],
) -> SystemAggregateMetrics:
    n = len(scores)
    if n == 0:
        return SystemAggregateMetrics(
            system=system,
            question_count=0,
            mean_company_coverage=0.0,
            full_company_coverage_rate=0.0,
            mean_key_fact_recall=0.0,
            mean_citation_accuracy=0.0,
            mean_hallucination_rate=0.0,
            mean_numerical_hallucination_rate=0.0,
            mean_qualitative_hallucination_rate=0.0,
            mean_cross_company_hallucination_rate=0.0,
            mean_confidence_score=0.0,
            mean_total_latency_ms=0.0,
            p50_total_latency_ms=0.0,
            p95_total_latency_ms=0.0,
            mean_retrieval_latency_ms=0.0,
            mean_generation_latency_ms=0.0,
            mean_tokens_per_query=0.0,
            total_tokens=0,
            total_approximate_cost_usd=0.0,
        )

    def mean(values: list[float]) -> float:
        return round(sum(values) / n, 4)

    latencies = [s.total_latency_ms for s in scores]
    total_tokens_sum = sum(s.total_tokens for s in scores)

    return SystemAggregateMetrics(
        system=system,
        question_count=n,
        mean_company_coverage=mean([s.company_coverage for s in scores]),
        full_company_coverage_rate=round(
            sum(1 for s in scores if s.company_coverage == 1.0) / n, 4
        ),
        mean_key_fact_recall=mean([s.key_fact_recall for s in scores]),
        mean_citation_accuracy=mean([s.citation_accuracy for s in scores]),
        mean_hallucination_rate=mean([s.overall_hallucination_rate for s in scores]),
        mean_numerical_hallucination_rate=mean(
            [s.numerical_hallucination_rate for s in scores]
        ),
        mean_qualitative_hallucination_rate=mean(
            [s.qualitative_hallucination_rate for s in scores]
        ),
        mean_cross_company_hallucination_rate=mean(
            [s.cross_company_hallucination_rate for s in scores]
        ),
        mean_confidence_score=mean([s.confidence_score for s in scores]),
        mean_total_latency_ms=round(sum(latencies) / n, 2),
        p50_total_latency_ms=_percentile(latencies, 50.0),
        p95_total_latency_ms=_percentile(latencies, 95.0),
        mean_retrieval_latency_ms=round(
            sum(s.retrieval_latency_ms for s in scores) / n, 2
        ),
        mean_generation_latency_ms=round(
            sum(s.generation_latency_ms for s in scores) / n, 2
        ),
        mean_tokens_per_query=round(total_tokens_sum / n, 1),
        total_tokens=total_tokens_sum,
        total_approximate_cost_usd=round(
            sum(s.approximate_cost_usd for s in scores), 6
        ),
    )


def load_checkpoints(
    checkpoint_path: Path,
    *,
    expected_corpus_sha256: str | None = None,
) -> dict[tuple[str, str], CheckpointRecord]:
    """Load valid completed checkpoint records keyed by (question_id, system)."""
    if not checkpoint_path.exists():
        return {}

    records: dict[tuple[str, str], CheckpointRecord] = {}
    for line_no, raw_line in enumerate(
        checkpoint_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = CheckpointRecord.model_validate_json(line)
        except Exception as exc:
            print(
                f"[WARN] Skipping invalid checkpoint line {line_no}: {exc}",
                file=sys.stderr,
            )
            continue

        if record.status != "completed":
            continue
        if (
            expected_corpus_sha256 is not None
            and record.corpus_sha256 != expected_corpus_sha256
        ):
            raise ValueError(
                f"Checkpoint line {line_no} corpus SHA-256 mismatch "
                f"(checkpoint={record.corpus_sha256[:12]}..., "
                f"active={expected_corpus_sha256[:12]}...). "
                "Re-run with --fresh to start a clean benchmark."
            )
        records[(record.question_id, record.system)] = record

    return records


def _append_jsonl(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(model.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _build_report_from_scores(
    *,
    records: dict[tuple[str, str], CheckpointRecord],
    questions: list[BenchmarkQuestion],
    corpus_sha256: str,
    corpus_chunk_count: int = 0,
    model_name: str = "",
    top_k: int = 8,
    delay_seconds: float = 0.0,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    retry_max_delay: float = 30.0,
    run_flags: dict[str, object] | None = None,
) -> BenchmarkRunReport:
    question_ids = {q.id for q in questions}
    finsight_scores: list[SystemQuestionScore] = []
    naive_scores: list[SystemQuestionScore] = []
    by_category: dict[str, dict[str, list[SystemQuestionScore]]] = defaultdict(
        lambda: {"finsight": [], "naive_rag": []}
    )
    observed_models: set[str] = set()

    for q in questions:
        for sys_name, bucket in (
            ("finsight", finsight_scores),
            ("naive_rag", naive_scores),
        ):
            rec = records.get((q.id, sys_name))
            if rec is None:
                continue
            bucket.append(rec.score)
            by_category[q.category.value][sys_name].append(rec.score)
            if rec.model_name and rec.model_name != "none":
                observed_models.add(rec.model_name)

    category_summaries = {
        category: {
            "finsight": aggregate_scores("finsight", pairs["finsight"]),
            "naive_rag": aggregate_scores("naive_rag", pairs["naive_rag"]),
        }
        for category, pairs in sorted(by_category.items())
    }

    resolved_model = model_name or ", ".join(sorted(observed_models)) or "unknown"
    completed_pairs = sum(
        1 for (qid, _sys) in records if qid in question_ids
    )

    return BenchmarkRunReport(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        corpus_sha256=corpus_sha256,
        corpus_chunk_count=corpus_chunk_count,
        model_name=resolved_model,
        top_k=top_k,
        delay_seconds=delay_seconds,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
        retry_max_delay=retry_max_delay,
        question_count=len(questions),
        completed_pairs=completed_pairs,
        total_expected_pairs=len(questions) * 2,
        run_flags=run_flags or {},
        finsight_summary=aggregate_scores("finsight", finsight_scores),
        naive_rag_summary=aggregate_scores("naive_rag", naive_scores),
        category_summaries=category_summaries,
        per_question_scores=finsight_scores + naive_scores,
    )


def run_benchmark(
    *,
    finsight: PipelineRunnerProtocol,
    naive_rag: NaiveRunnerProtocol,
    evaluator: AnswerEvaluator | None = None,
    questions: list[BenchmarkQuestion] | None = None,
    corpus_sha256: str = "unpinned",
    corpus_chunk_count: int = 0,
    top_k: int = 8,
    delay_seconds: float = 0.0,
    checkpoint_path: Path | None = None,
    failures_path: Path | None = None,
    resume: bool = True,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    retry_max_delay: float = 30.0,
    run_flags: dict[str, object] | None = None,
) -> BenchmarkRunReport:
    """
    Execute FinSight vs NaiveDenseRAG over the benchmark question set.

    When `checkpoint_path` is provided, each completed (question_id, system)
    pair is persisted immediately to JSONL so runs can resume cleanly after
    interruptions or quota exhaustion. Fatal errors are never recorded as
    completed; they are appended to `failures_path` and re-raised.
    """
    active_questions = questions if questions is not None else BENCHMARK_QUESTIONS
    active_evaluator = evaluator or AnswerEvaluator()

    records: dict[tuple[str, str], CheckpointRecord] = {}
    if checkpoint_path is not None and resume:
        records = load_checkpoints(
            checkpoint_path,
            expected_corpus_sha256=corpus_sha256,
        )

    made_api_call = False

    def pace_if_needed() -> None:
        if made_api_call and delay_seconds > 0.0:
            time.sleep(delay_seconds)

    def record_failure(question_id: str, system: Literal["finsight", "naive_rag"], exc: Exception) -> None:
        if failures_path is None:
            return
        _append_jsonl(
            failures_path,
            FailureRecord(
                question_id=question_id,
                system=system,
                recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                error_type=type(exc).__name__,
                error_message=str(exc),
            ),
        )

    for idx, question in enumerate(active_questions, start=1):
        # --- FinSight Multi-Agent ---
        fs_key = (question.id, "finsight")
        if fs_key in records:
            print(f"[{idx}/{len(active_questions)}] {question.id} finsight: skipped (cached)")
        else:
            pace_if_needed()
            print(f"[{idx}/{len(active_questions)}] {question.id} finsight: running...")
            try:
                fs_result = finsight.run(question.query)
            except Exception as exc:
                record_failure(question.id, "finsight", exc)
                print(
                    f"[ERROR] {question.id} finsight failed ({type(exc).__name__}): {exc}",
                    file=sys.stderr,
                )
                raise
            made_api_call = True

            fs_report = active_evaluator.evaluate(fs_result)
            fs_tickers: set[str] = set()
            fs_chunk_ids: list[str] = []
            for specialist in (fs_result.research_result, fs_result.risk_result):
                if specialist is not None:
                    for ch in specialist.retrieved_chunks:
                        fs_tickers.add(ch.company_ticker)
                        if ch.chunk_id not in fs_chunk_ids:
                            fs_chunk_ids.append(ch.chunk_id)

            fs_score = _score_system_question(
                system="finsight",
                question=question,
                answer=fs_result.final_answer or "",
                retrieved_tickers=fs_tickers,
                report=fs_report,
            )
            fs_missing = (
                [c.value for c in fs_result.synthesis_result.missing_companies]
                if fs_result.synthesis_result is not None
                else []
            )
            fs_record = CheckpointRecord(
                question_id=question.id,
                system="finsight",
                recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                corpus_sha256=corpus_sha256,
                model_name=fs_report.performance.model_name,
                answer=fs_result.final_answer or "",
                retrieved_chunk_ids=fs_chunk_ids,
                missing_companies=fs_missing,
                score=fs_score,
            )
            records[fs_key] = fs_record
            if checkpoint_path is not None:
                _append_jsonl(checkpoint_path, fs_record)
            print(
                f"  -> ok | recall={fs_score.key_fact_recall:.2f} "
                f"cov={fs_score.company_coverage:.2f} "
                f"cit={fs_score.citation_accuracy:.2f} "
                f"lat={fs_score.total_latency_ms:.0f}ms "
                f"tok={fs_score.total_tokens}"
            )

        # --- Naive Dense RAG ---
        nv_key = (question.id, "naive_rag")
        if nv_key in records:
            print(f"[{idx}/{len(active_questions)}] {question.id} naive_rag: skipped (cached)")
        else:
            pace_if_needed()
            print(f"[{idx}/{len(active_questions)}] {question.id} naive_rag: running...")
            try:
                naive_result = naive_rag.run(question.query)
            except Exception as exc:
                record_failure(question.id, "naive_rag", exc)
                print(
                    f"[ERROR] {question.id} naive_rag failed ({type(exc).__name__}): {exc}",
                    file=sys.stderr,
                )
                raise
            made_api_call = True

            naive_syn = naive_result.to_synthesis_result(
                expected_companies=question.expected_companies,
                query_type=(
                    QueryType.COMPARISON
                    if len(question.expected_companies) > 1
                    else QueryType.FUNDAMENTAL
                ),
            )
            naive_evidence = {c.chunk_id: c for c in naive_result.retrieved_chunks}
            naive_report = active_evaluator.evaluate_synthesis(
                naive_syn,
                evidence_by_id=naive_evidence,
                total_usage=naive_result.usage,
            )
            naive_report = naive_report.model_copy(
                update={
                    "performance": naive_report.performance.model_copy(
                        update={
                            "total_latency_ms": naive_result.total_ms,
                            "retrieval_latency_ms": naive_result.retrieval_ms,
                            "generation_latency_ms": naive_result.generation_ms,
                        }
                    )
                }
            )
            naive_tickers = {c.company_ticker for c in naive_result.retrieved_chunks}
            naive_score = _score_system_question(
                system="naive_rag",
                question=question,
                answer=naive_result.answer,
                retrieved_tickers=naive_tickers,
                report=naive_report,
            )
            nv_record = CheckpointRecord(
                question_id=question.id,
                system="naive_rag",
                recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                corpus_sha256=corpus_sha256,
                model_name=naive_report.performance.model_name,
                answer=naive_result.answer,
                retrieved_chunk_ids=[c.chunk_id for c in naive_result.retrieved_chunks],
                missing_companies=[c.value for c in naive_syn.missing_companies],
                score=naive_score,
            )
            records[nv_key] = nv_record
            if checkpoint_path is not None:
                _append_jsonl(checkpoint_path, nv_record)
            print(
                f"  -> ok | recall={naive_score.key_fact_recall:.2f} "
                f"cov={naive_score.company_coverage:.2f} "
                f"cit={naive_score.citation_accuracy:.2f} "
                f"lat={naive_score.total_latency_ms:.0f}ms "
                f"tok={naive_score.total_tokens}"
            )

    return _build_report_from_scores(
        records=records,
        questions=active_questions,
        corpus_sha256=corpus_sha256,
        corpus_chunk_count=corpus_chunk_count,
        top_k=top_k,
        delay_seconds=delay_seconds,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
        retry_max_delay=retry_max_delay,
        run_flags=run_flags,
    )


def format_markdown_tables(report: BenchmarkRunReport) -> str:
    """Render Markdown accuracy, performance, and category comparison tables."""
    fs = report.finsight_summary
    nv = report.naive_rag_summary

    lines = [
        "# FinSight vs Naive Dense RAG Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Model:** `{report.model_name or 'unknown'}`",
        f"- **Pinned Corpus SHA-256:** `{report.corpus_sha256}`",
        f"- **Corpus Chunks:** `{report.corpus_chunk_count}`",
        f"- **top_k:** `{report.top_k}` | **delay_seconds:** `{report.delay_seconds}` | **max_retries:** `{report.max_retries}`",
        f"- **Questions Evaluated:** `{report.question_count}` (completed pairs: `{report.completed_pairs}/{report.total_expected_pairs}`)",
        "",
        "## Accuracy & Grounding Comparison",
        "",
        "| Metric | FinSight (Multi-Agent + Hybrid RRF) | Naive Dense RAG |",
        "|---|---:|---:|",
        f"| Mean Company Coverage | {fs.mean_company_coverage:.3f} | {nv.mean_company_coverage:.3f} |",
        f"| Full Company Coverage Rate | {fs.full_company_coverage_rate:.3f} | {nv.full_company_coverage_rate:.3f} |",
        f"| Mean Key-Fact Recall | {fs.mean_key_fact_recall:.3f} | {nv.mean_key_fact_recall:.3f} |",
        f"| Mean Citation Accuracy | {fs.mean_citation_accuracy:.3f} | {nv.mean_citation_accuracy:.3f} |",
        f"| Overall Hallucination Rate | {fs.mean_hallucination_rate:.3f} | {nv.mean_hallucination_rate:.3f} |",
        f"| Numerical Hallucination Rate | {fs.mean_numerical_hallucination_rate:.3f} | {nv.mean_numerical_hallucination_rate:.3f} |",
        f"| Qualitative Hallucination Rate | {fs.mean_qualitative_hallucination_rate:.3f} | {nv.mean_qualitative_hallucination_rate:.3f} |",
        f"| Cross-Company Hallucination Rate | {fs.mean_cross_company_hallucination_rate:.3f} | {nv.mean_cross_company_hallucination_rate:.3f} |",
        f"| Mean Confidence Score | {fs.mean_confidence_score:.3f} | {nv.mean_confidence_score:.3f} |",
        "",
        "## Performance & Cost Comparison",
        "",
        "| Metric | FinSight (Multi-Agent + Hybrid RRF) | Naive Dense RAG |",
        "|---|---:|---:|",
        f"| Mean Total Latency (ms) | {fs.mean_total_latency_ms:.2f} | {nv.mean_total_latency_ms:.2f} |",
        f"| p50 Total Latency (ms) | {fs.p50_total_latency_ms:.2f} | {nv.p50_total_latency_ms:.2f} |",
        f"| p95 Total Latency (ms) | {fs.p95_total_latency_ms:.2f} | {nv.p95_total_latency_ms:.2f} |",
        f"| Mean Retrieval Latency (ms) | {fs.mean_retrieval_latency_ms:.2f} | {nv.mean_retrieval_latency_ms:.2f} |",
        f"| Mean Generation Latency (ms) | {fs.mean_generation_latency_ms:.2f} | {nv.mean_generation_latency_ms:.2f} |",
        f"| Mean Tokens / Query | {fs.mean_tokens_per_query:.1f} | {nv.mean_tokens_per_query:.1f} |",
        f"| Total Tokens | {fs.total_tokens} | {nv.total_tokens} |",
        f"| Total Approximate Cost (USD) | ${fs.total_approximate_cost_usd:.6f} | ${nv.total_approximate_cost_usd:.6f} |",
        "",
        "## Category Breakdown (Key-Fact Recall / Company Coverage)",
        "",
        "| Category | N | FinSight Recall | Naive Recall | FinSight Cov | Naive Cov |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for category, pair in report.category_summaries.items():
        c_fs = pair["finsight"]
        c_nv = pair["naive_rag"]
        lines.append(
            f"| {category} | {c_fs.question_count} | "
            f"{c_fs.mean_key_fact_recall:.3f} | {c_nv.mean_key_fact_recall:.3f} | "
            f"{c_fs.mean_company_coverage:.3f} | {c_nv.mean_company_coverage:.3f} |"
        )

    return "\n".join(lines) + "\n"


def save_benchmark_outputs(
    report: BenchmarkRunReport,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "latest_benchmark.json"
    md_path = results_dir / "latest_benchmark.md"

    json_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(format_markdown_tables(report), encoding="utf-8")
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run quota-safe, resumable FinSight 30-question benchmark."
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=0,
        help="0-based starting index into BENCHMARK_QUESTIONS (default: 0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of questions to evaluate from start-idx.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Chunks retrieved per company / naive query (default: 8).",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=4.0,
        help="Sleep delay between consecutive LLM-calling evaluations (default: 4.0).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Discard existing checkpoint.jsonl and start fresh.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Resume from existing checkpoint.jsonl (enabled by default unless --fresh).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Output directory for checkpoint, JSON, and Markdown reports.",
    )
    args = parser.parse_args()

    from src.retrieval.dense import DenseRetriever

    if args.start_idx < 0:
        raise ValueError("--start-idx must be >= 0.")
    if args.delay_seconds < 0:
        raise ValueError("--delay-seconds must be >= 0.")

    resume_mode = not args.fresh
    checkpoint_path = args.results_dir / CHECKPOINT_FILENAME
    failures_path = args.results_dir / FAILURES_FILENAME
    if args.fresh and checkpoint_path.exists():
        checkpoint_path.unlink()

    chunks = load_chunks_from_chroma()
    manifest = verify_corpus_manifest(chunks, DEFAULT_MANIFEST_PATH)
    print(
        f"Verified pinned corpus: {manifest.total_chunks} chunks "
        f"(sha256={manifest.corpus_sha256[:16]}...)"
    )

    max_retries = int(os.getenv("FINSIGHT_LLM_MAX_RETRIES", "3"))
    retry_base_delay = float(os.getenv("FINSIGHT_LLM_RETRY_BASE_DELAY", "1.0"))
    retry_max_delay = float(os.getenv("FINSIGHT_LLM_RETRY_MAX_DELAY", "30.0"))

    finsight = FinSightPipeline.from_chroma(default_top_k=args.top_k)
    naive_rag = NaiveDenseRAG(dense_retriever=DenseRetriever(), top_k=args.top_k)

    end_idx = (
        args.start_idx + args.limit
        if args.limit is not None
        else len(BENCHMARK_QUESTIONS)
    )
    subset = BENCHMARK_QUESTIONS[args.start_idx : end_idx]

    run_flags: dict[str, object] = {
        "start_idx": args.start_idx,
        "limit": args.limit,
        "top_k": args.top_k,
        "delay_seconds": args.delay_seconds,
        "resume": resume_mode,
        "fresh": args.fresh,
    }

    try:
        report = run_benchmark(
            finsight=finsight,
            naive_rag=naive_rag,
            questions=subset,
            corpus_sha256=manifest.corpus_sha256,
            corpus_chunk_count=manifest.total_chunks,
            top_k=args.top_k,
            delay_seconds=args.delay_seconds,
            checkpoint_path=checkpoint_path,
            failures_path=failures_path,
            resume=resume_mode,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            retry_max_delay=retry_max_delay,
            run_flags=run_flags,
        )
    except Exception:
        # Persist partial progress report without marking the failed item complete.
        partial_records = load_checkpoints(
            checkpoint_path,
            expected_corpus_sha256=manifest.corpus_sha256,
        )
        if partial_records:
            partial_report = _build_report_from_scores(
                records=partial_records,
                questions=BENCHMARK_QUESTIONS,
                corpus_sha256=manifest.corpus_sha256,
                corpus_chunk_count=manifest.total_chunks,
                top_k=args.top_k,
                delay_seconds=args.delay_seconds,
                max_retries=max_retries,
                retry_base_delay=retry_base_delay,
                retry_max_delay=retry_max_delay,
                run_flags=run_flags,
            )
            save_benchmark_outputs(partial_report, args.results_dir)
            print(
                f"Saved partial checkpoint ({partial_report.completed_pairs}/"
                f"{partial_report.total_expected_pairs} pairs) to {checkpoint_path}. "
                "Re-run without --fresh to resume.",
                file=sys.stderr,
            )
        sys.exit(2)

    json_path, md_path = save_benchmark_outputs(report, args.results_dir)
    print("\n" + format_markdown_tables(report))
    print(f"Checkpoint file: {checkpoint_path}")
    print(f"Saved JSON report to: {json_path}")
    print(f"Saved Markdown report to: {md_path}")


if __name__ == "__main__":
    main()
