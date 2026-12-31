"""
End-to-end multi-agent pipeline orchestrator for FinSight.

Coordinates:
    Router -> ResearchAgent / RiskAgent -> SynthesisAgent

Also provides local corpus bootstrapping from the persistent ChromaDB index so
BM25Retriever and HybridRetriever can be initialized without re-fetching SEC
filings from EDGAR on every startup.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agents.common import HybridRetrieverProtocol, resolve_dynamic_top_k
from src.agents.llm import LLMUsage, OpenAIStructuredLLM, StructuredMode
from src.agents.research import OpenAIResearchLLM, ResearchAgent, ResearchResult
from src.agents.risk import OpenAIRiskLLM, RiskAgent, RiskResult
from src.agents.router import AgentType, Router, RoutingDecision
from src.agents.synthesis import OpenAISynthesisLLM, SynthesisAgent, SynthesisResult
from src.models import Chunk, SectionID


DEFAULT_CHROMA_PATH = Path("data/chroma")
DEFAULT_COLLECTION_NAME = "finsight_chunks"


class PipelineTiming(BaseModel):
    """Latency breakdown (in milliseconds) for a single pipeline run."""

    model_config = ConfigDict(frozen=True)

    routing_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    research_ms: float = 0.0
    risk_ms: float = 0.0
    synthesis_ms: float = 0.0
    total_ms: float = 0.0


class PipelineResult(BaseModel):
    """Complete output of a FinSightPipeline execution."""

    model_config = ConfigDict(frozen=True)

    query: str
    status: Literal["completed", "needs_clarification"]
    routing_decision: RoutingDecision
    research_result: ResearchResult | None = None
    risk_result: RiskResult | None = None
    synthesis_result: SynthesisResult | None = None
    final_answer: str | None = None
    confidence_score: float | None = None
    clarification_reason: str | None = None
    timing: PipelineTiming
    total_usage: LLMUsage = Field(default_factory=LLMUsage)


def load_chunks_from_chroma(
    persist_path: Path = DEFAULT_CHROMA_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[Chunk]:
    """
    Reconstruct canonical Chunk objects from an existing ChromaDB collection.

    Avoids re-downloading and re-chunking SEC filings from EDGAR when the
    persistent vector store has already been built.
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(persist_path))
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"ChromaDB collection '{collection_name}' could not be loaded from "
            f"'{persist_path}'. Build the index first."
        ) from exc

    count = collection.count()
    if count == 0:
        raise RuntimeError(
            f"ChromaDB collection '{collection_name}' at '{persist_path}' is empty."
        )

    payload = collection.get(include=["documents", "metadatas"])
    ids = payload.get("ids") or []
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []

    chunks: list[Chunk] = []
    for chunk_id, document, metadata in zip(ids, documents, metadatas):
        chunks.append(
            Chunk(
                id=str(chunk_id),
                company_ticker=str(metadata["company_ticker"]),
                company_name=str(metadata["company_name"]),
                filing_year=int(metadata["filing_year"]),
                filing_type=str(metadata["filing_type"]),
                section_id=SectionID(str(metadata["section_id"])),
                section_name=str(metadata["section_name"]),
                text=str(document),
                char_start=int(metadata["char_start"]),
                char_end=int(metadata["char_end"]),
                token_count=int(metadata.get("token_count", 0)),
                chunk_index=int(metadata["chunk_index"]),
                total_chunks=int(metadata["total_chunks"]),
            )
        )

    chunks.sort(key=lambda c: c.id)
    return chunks


def build_hybrid_retriever_from_chroma(
    persist_path: Path = DEFAULT_CHROMA_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> HybridRetrieverProtocol:
    """
    Construct BM25Retriever, DenseRetriever, and HybridRetriever from ChromaDB.
    """
    from src.retrieval.bm25 import BM25Retriever
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.hybrid import HybridRetriever

    chunks = load_chunks_from_chroma(
        persist_path=persist_path,
        collection_name=collection_name,
    )
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever(
        persist_path=persist_path,
        collection_name=collection_name,
    )
    return HybridRetriever(bm25_retriever=bm25, dense_retriever=dense)


class FinSightPipeline:
    """
    Coordinates FinSight's deterministic Router and multi-agent execution.

    Specialist agents run sequentially by default to stay respectful of
    free-tier LLM rate limits while keeping execution deterministic.
    """

    def __init__(
        self,
        *,
        router: Router | None = None,
        research_agent: ResearchAgent,
        risk_agent: RiskAgent,
        synthesis_agent: SynthesisAgent,
        dynamic_top_k: bool = False,
    ) -> None:
        self._router = router or Router()
        self._research_agent = research_agent
        self._risk_agent = risk_agent
        self._synthesis_agent = synthesis_agent
        self._dynamic_top_k = dynamic_top_k

    @classmethod
    def from_retriever(
        cls,
        retriever: HybridRetrieverProtocol,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        structured_mode: StructuredMode | None = None,
        default_top_k: int = 8,
    ) -> FinSightPipeline:
        """Build a pipeline around a shared retriever and OpenAI-compatible LLM config."""
        # Construct individual agent adapters sharing the same LLM configuration
        # so Research, Risk, and Synthesis all honor BYOK or env settings.
        research_llm = OpenAIResearchLLM(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            structured_mode=structured_mode,
        )
        risk_llm = OpenAIRiskLLM(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            structured_mode=structured_mode,
        )
        synthesis_llm = OpenAISynthesisLLM(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            structured_mode=structured_mode,
        )
        return cls(
            router=Router(),
            research_agent=ResearchAgent(
                retriever=retriever,
                llm_client=research_llm,
                default_top_k=default_top_k,
            ),
            risk_agent=RiskAgent(
                retriever=retriever,
                llm_client=risk_llm,
                default_top_k=default_top_k,
            ),
            synthesis_agent=SynthesisAgent(llm_client=synthesis_llm),
        )

    @classmethod
    def from_chroma(
        cls,
        *,
        persist_path: Path = DEFAULT_CHROMA_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        structured_mode: StructuredMode | None = None,
        default_top_k: int = 8,
    ) -> FinSightPipeline:
        """Build a complete local pipeline backed by the persistent ChromaDB corpus."""
        retriever = build_hybrid_retriever_from_chroma(
            persist_path=persist_path,
            collection_name=collection_name,
        )
        return cls.from_retriever(
            retriever,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            structured_mode=structured_mode,
            default_top_k=default_top_k,
        )

    def run(
        self,
        query: str,
        *,
        company_filters: str | Sequence[str] | None = None,
        top_k: int | None = None,
    ) -> PipelineResult:
        """Execute routing, specialist retrieval/analysis, and synthesis."""
        total_start = perf_counter()

        route_start = perf_counter()
        decision = self._router.route(query, company_filters=company_filters)
        routing_ms = _elapsed_ms(route_start)

        if decision.needs_clarification:
            return PipelineResult(
                query=decision.query,
                status="needs_clarification",
                routing_decision=decision,
                clarification_reason=decision.clarification_reason,
                timing=PipelineTiming(
                    routing_ms=routing_ms,
                    total_ms=_elapsed_ms(total_start),
                ),
                total_usage=LLMUsage(),
            )

        research_result: ResearchResult | None = None
        risk_result: RiskResult | None = None
        research_ms = 0.0
        risk_ms = 0.0

        effective_top_k = resolve_dynamic_top_k(
            len(decision.companies),
            base_top_k=top_k if top_k is not None else 8,
            enabled=self._dynamic_top_k,
        )

        if AgentType.RESEARCH in decision.agents:
            research_start = perf_counter()
            research_result = self._research_agent.run(decision, top_k=effective_top_k)
            research_ms = _elapsed_ms(research_start)

        if AgentType.RISK in decision.agents:
            risk_start = perf_counter()
            risk_result = self._risk_agent.run(decision, top_k=effective_top_k)
            risk_ms = _elapsed_ms(risk_start)

        synthesis_start = perf_counter()
        synthesis_result = self._synthesis_agent.run(
            decision,
            research_result=research_result,
            risk_result=risk_result,
        )
        synthesis_ms = _elapsed_ms(synthesis_start)

        total_usage = _sum_usage(research_result, risk_result, synthesis_result)
        retrieval_ms = round(
            (research_result.retrieval_ms if research_result is not None else 0.0)
            + (risk_result.retrieval_ms if risk_result is not None else 0.0),
            3,
        )
        generation_ms = round(
            (research_result.generation_ms if research_result is not None else 0.0)
            + (risk_result.generation_ms if risk_result is not None else 0.0)
            + synthesis_result.generation_ms,
            3,
        )

        return PipelineResult(
            query=decision.query,
            status="completed",
            routing_decision=decision,
            research_result=research_result,
            risk_result=risk_result,
            synthesis_result=synthesis_result,
            final_answer=synthesis_result.final_answer,
            confidence_score=synthesis_result.confidence_score,
            clarification_reason=None,
            timing=PipelineTiming(
                routing_ms=routing_ms,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                research_ms=research_ms,
                risk_ms=risk_ms,
                synthesis_ms=synthesis_ms,
                total_ms=_elapsed_ms(total_start),
            ),
            total_usage=total_usage,
        )


def _elapsed_ms(start_time: float) -> float:
    return round((perf_counter() - start_time) * 1000.0, 3)


def _sum_usage(
    research_result: ResearchResult | None,
    risk_result: RiskResult | None,
    synthesis_result: SynthesisResult,
) -> LLMUsage:
    usages = [synthesis_result.usage]
    if research_result is not None:
        usages.append(research_result.usage)
    if risk_result is not None:
        usages.append(risk_result.usage)

    return LLMUsage(
        prompt_tokens=sum(u.prompt_tokens for u in usages),
        completion_tokens=sum(u.completion_tokens for u in usages),
        total_tokens=sum(u.total_tokens for u in usages),
    )
