"""
Framework-agnostic service layer backing the FinSight FastAPI backend.

Handles:
- Lazy, cached HybridRetriever construction from persistent ChromaDB
- Per-request BYOK LLM overrides (never logged or returned)
- Non-blocking post-hoc evaluation tracking keyed by request_id
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from threading import Lock
from uuid import uuid4

from benchmark.manifest import DEFAULT_MANIFEST_PATH, load_corpus_manifest
from src.agents.common import HybridRetrieverProtocol
from src.agents.pipeline import (
    DEFAULT_CHROMA_PATH,
    DEFAULT_COLLECTION_NAME,
    FinSightPipeline,
    PipelineResult,
    build_hybrid_retriever_from_chroma,
)
from src.agents.router import CompanyTicker
from src.api.schemas import (
    CompaniesResponse,
    CompanyInfo,
    EvaluationStatusResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from src.evaluation.evaluator import AnswerEvaluator, EvaluationReport


_DEFAULT_DISPLAY_NAMES: dict[CompanyTicker, str] = {
    CompanyTicker.AAPL: "Apple Inc.",
    CompanyTicker.MSFT: "Microsoft Corporation",
    CompanyTicker.NVDA: "NVIDIA Corporation",
    CompanyTicker.GOOGL: "Alphabet Inc.",
    CompanyTicker.META: "Meta Platforms, Inc.",
}


class FinSightService:
    """Orchestrates query execution, BYOK isolation, and async evaluation."""

    def __init__(
        self,
        *,
        persist_path: Path = DEFAULT_CHROMA_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        manifest_path: Path = DEFAULT_MANIFEST_PATH,
        retriever: HybridRetrieverProtocol | None = None,
        pipeline_factory: Callable[[QueryRequest, HybridRetrieverProtocol], FinSightPipeline]
        | None = None,
        evaluator: AnswerEvaluator | None = None,
        max_stored_evaluations: int = 200,
    ) -> None:
        self._persist_path = persist_path
        self._collection_name = collection_name
        self._manifest_path = manifest_path
        self._retriever = retriever
        self._retriever_lock = Lock()
        self._pipeline_factory = pipeline_factory
        self._evaluator = evaluator or AnswerEvaluator()
        self._max_stored_evaluations = max_stored_evaluations
        self._eval_futures: OrderedDict[str, Future[EvaluationReport]] = OrderedDict()
        self._eval_lock = Lock()

    def health(self) -> HealthResponse:
        chroma_ready = self._persist_path.exists()
        corpus_chunks = 0
        if self._manifest_path.exists():
            try:
                manifest = load_corpus_manifest(self._manifest_path)
                corpus_chunks = manifest.total_chunks
            except Exception:
                corpus_chunks = 0
        return HealthResponse(
            status="ok",
            chroma_ready=chroma_ready,
            corpus_chunks=corpus_chunks,
        )

    def list_companies(self) -> CompaniesResponse:
        if self._manifest_path.exists():
            manifest = load_corpus_manifest(self._manifest_path)
            companies: list[CompanyInfo] = []
            for ticker in CompanyTicker:
                pin = manifest.companies.get(ticker.value)
                if pin is not None:
                    companies.append(
                        CompanyInfo(
                            ticker=ticker,
                            company_name=pin.company_name,
                            filing_year=pin.filing_year,
                            filing_type=pin.filing_type,
                            chunk_count=pin.chunk_count,
                            sections=pin.sections,
                        )
                    )
                else:
                    companies.append(
                        CompanyInfo(
                            ticker=ticker,
                            company_name=_DEFAULT_DISPLAY_NAMES[ticker],
                        )
                    )
            return CompaniesResponse(
                companies=companies,
                total_chunks=manifest.total_chunks,
                corpus_sha256=manifest.corpus_sha256,
            )

        return CompaniesResponse(
            companies=[
                CompanyInfo(
                    ticker=ticker,
                    company_name=_DEFAULT_DISPLAY_NAMES[ticker],
                )
                for ticker in CompanyTicker
            ],
            total_chunks=0,
            corpus_sha256=None,
        )

    def answer_query(self, request: QueryRequest) -> QueryResponse:
        request_id = uuid4().hex
        retriever = self._get_retriever()
        pipeline = self._build_pipeline(request, retriever)

        result: PipelineResult = pipeline.run(
            request.query,
            company_filters=request.company_filters,
            top_k=request.top_k,
        )

        if result.status == "needs_clarification" or result.synthesis_result is None:
            return QueryResponse(
                request_id=request_id,
                query=result.query,
                status="needs_clarification",
                routing_decision=result.routing_decision,
                clarification_reason=result.clarification_reason,
                timing=result.timing,
                total_usage=result.total_usage,
                evaluation_status="skipped",
            )

        evaluation_status = "skipped"
        if request.run_evaluation:
            future = self._evaluator.evaluate_async(result)
            with self._eval_lock:
                self._eval_futures[request_id] = future
                while len(self._eval_futures) > self._max_stored_evaluations:
                    self._eval_futures.popitem(last=False)
            evaluation_status = "pending"

        syn = result.synthesis_result
        return QueryResponse(
            request_id=request_id,
            query=result.query,
            status="completed",
            routing_decision=result.routing_decision,
            final_answer=syn.final_answer,
            claims=syn.claims,
            citations=syn.citations,
            conflicts_or_inconsistencies=syn.conflicts_or_inconsistencies,
            confidence_score=syn.confidence_score,
            confidence_breakdown=syn.confidence_breakdown,
            insufficient_evidence=syn.insufficient_evidence,
            limitations=syn.limitations,
            missing_companies=syn.missing_companies,
            clarification_reason=None,
            timing=result.timing,
            total_usage=result.total_usage,
            evaluation_status=evaluation_status,
        )

    def get_evaluation(self, request_id: str) -> EvaluationStatusResponse:
        with self._eval_lock:
            future = self._eval_futures.get(request_id)

        if future is None:
            return EvaluationStatusResponse(request_id=request_id, status="not_found")

        if not future.done():
            return EvaluationStatusResponse(request_id=request_id, status="pending")

        try:
            report = future.result()
        except Exception as exc:
            return EvaluationStatusResponse(
                request_id=request_id,
                status="failed",
                error=str(exc),
            )

        return EvaluationStatusResponse(
            request_id=request_id,
            status="completed",
            report=report,
        )

    def warmup(self) -> None:
        """Eagerly load ChromaDB, BM25, and the embedding model into memory."""
        self._get_retriever()

    def close(self) -> None:
        self._evaluator.close()

    def _get_retriever(self) -> HybridRetrieverProtocol:
        if self._retriever is not None:
            return self._retriever
        with self._retriever_lock:
            if self._retriever is None:
                self._retriever = build_hybrid_retriever_from_chroma(
                    persist_path=self._persist_path,
                    collection_name=self._collection_name,
                )
        return self._retriever

    def _build_pipeline(
        self,
        request: QueryRequest,
        retriever: HybridRetrieverProtocol,
    ) -> FinSightPipeline:
        if self._pipeline_factory is not None:
            return self._pipeline_factory(request, retriever)
        return FinSightPipeline.from_retriever(
            retriever,
            model=request.llm_model,
            api_key=request.llm_api_key,
            base_url=request.llm_base_url,
            structured_mode=request.llm_structured_mode,
            default_top_k=request.top_k,
        )
