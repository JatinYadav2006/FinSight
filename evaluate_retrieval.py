"""
Retrieval quality evaluation for FinSight.

Compares:
    1. BM25-only
    2. Dense-only
    3. Hybrid (BM25 + Dense + RRF)

Uses 10 representative queries across:
    - factual lookup
    - financial metrics
    - risk questions
    - strategy questions
    - cross-company comparison

This is a diagnostic evaluation, not a formal benchmark metric.
Ground-truth labels below are expected company/section targets used
only to make manual inspection faster.

Temporary script. Delete after evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.ingestion.edgar_client import EDGARClient
from src.ingestion.document_cleaner import DocumentCleaner
from src.ingestion.section_extractor import SectionExtractor
from src.ingestion.chunker import Chunker

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever


TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "META",
]

BM25_TOP_K = 8
DENSE_TOP_K = 8
HYBRID_TOP_K = 8


@dataclass(frozen=True)
class EvaluationQuery:
    query: str

    # None means a cross-company query.
    company_filter: str | None

    # Companies/sections we expect to see among the useful results.
    expected_companies: set[str]
    expected_sections: set[str]


QUERIES = [
    EvaluationQuery(
        query="What was Apple's net sales in 2025?",
        company_filter="AAPL",
        expected_companies={"AAPL"},
        expected_sections={
            "Management's Discussion and Analysis",
            "Financial Statements",
        },
    ),
    EvaluationQuery(
        query="What are Apple's main products and services?",
        company_filter="AAPL",
        expected_companies={"AAPL"},
        expected_sections={"Business"},
    ),
    EvaluationQuery(
        query="What are NVIDIA's main artificial intelligence businesses?",
        company_filter="NVDA",
        expected_companies={"NVDA"},
        expected_sections={"Business"},
    ),
    EvaluationQuery(
        query="What are Microsoft's major cloud revenue drivers?",
        company_filter="MSFT",
        expected_companies={"MSFT"},
        expected_sections={
            "Management's Discussion and Analysis",
            "Business",
        },
    ),
    EvaluationQuery(
        query="What risks does Meta identify for its business?",
        company_filter="META",
        expected_companies={"META"},
        expected_sections={"Risk Factors"},
    ),
    EvaluationQuery(
        query="What are Google's main sources of advertising revenue?",
        company_filter="GOOGL",
        expected_companies={"GOOGL"},
        expected_sections={
            "Business",
            "Management's Discussion and Analysis",
        },
    ),
    EvaluationQuery(
        query="What risks does NVIDIA identify around AI competition?",
        company_filter="NVDA",
        expected_companies={"NVDA"},
        expected_sections={"Risk Factors"},
    ),
    EvaluationQuery(
        query="How did Microsoft's revenue change in fiscal 2026?",
        company_filter="MSFT",
        expected_companies={"MSFT"},
        expected_sections={
            "Management's Discussion and Analysis",
            "Financial Statements",
        },
    ),
    EvaluationQuery(
        query="Compare AI strategies across NVIDIA and Microsoft",
        company_filter=None,
        expected_companies={"NVDA", "MSFT"},
        expected_sections={"Business"},
    ),
    EvaluationQuery(
        query="Compare advertising businesses across Meta and Google",
        company_filter=None,
        expected_companies={"META", "GOOGL"},
        expected_sections={
            "Business",
            "Management's Discussion and Analysis",
        },
    ),
]


# ---------------------------------------------------------------------------
# Build canonical corpus.
# ---------------------------------------------------------------------------

client = EDGARClient()
cleaner = DocumentCleaner()
extractor = SectionExtractor()
chunker = Chunker()

all_chunks = []

print("Building FinSight corpus...\n")

for ticker in TICKERS:
    print(f"Processing {ticker}...")

    raw = client.get_latest_10k(ticker)
    clean = cleaner.clean(raw)
    sections = extractor.extract(clean)

    ticker_chunks = []

    for section in sections:
        ticker_chunks.extend(
            chunker.chunk(section)
        )

    all_chunks.extend(ticker_chunks)

    print(
        f"  Sections: {len(sections)}"
        f"\n  Chunks: {len(ticker_chunks)}\n"
    )


print("=" * 80)
print(f"TOTAL CHUNKS: {len(all_chunks)}")
print("=" * 80)


# ---------------------------------------------------------------------------
# Build retrievers.
# ---------------------------------------------------------------------------

print("\nBuilding BM25 retriever...")
bm25 = BM25Retriever(all_chunks)

print("Loading dense retriever...")
dense = DenseRetriever()

print("Building hybrid retriever...")
hybrid = HybridRetriever(
    bm25_retriever=bm25,
    dense_retriever=dense,
)

print("Retrieval stack ready.")


# ---------------------------------------------------------------------------
# Helper for displaying results.
# ---------------------------------------------------------------------------

def print_result(
    rank: int,
    result,
    score_label: str,
    score: float,
) -> None:
    chunk = result.chunk if hasattr(result, "chunk") else result

    print(
        f"  {rank}. "
        f"{chunk.id} | "
        f"{chunk.company_ticker} | "
        f"{chunk.section_name} | "
        f"{score_label}={score:.4f}"
    )

    print(
        f"     {chunk.text[:220]!r}"
    )


def evaluate_hits(
    results,
    expected_companies: set[str],
    expected_sections: set[str],
) -> tuple[bool, bool]:
    """
    Returns:
        company_hit
        section_hit

    Diagnostic only. This is not a formal retrieval metric.
    """
    companies = {
        result.chunk.company_ticker
        for result in results
    }

    sections = {
        result.chunk.section_name
        for result in results
    }

    company_hit = bool(
        companies & expected_companies
    )

    section_hit = bool(
        sections & expected_sections
    )

    return company_hit, section_hit


# ---------------------------------------------------------------------------
# Run evaluation.
# ---------------------------------------------------------------------------

for number, evaluation in enumerate(
    QUERIES,
    start=1,
):
    print("\n")
    print("#" * 80)
    print(
        f"QUERY {number}/{len(QUERIES)}: "
        f"{evaluation.query}"
    )
    print(
        f"COMPANY FILTER: "
        f"{evaluation.company_filter}"
    )
    print(
        f"EXPECTED COMPANIES: "
        f"{sorted(evaluation.expected_companies)}"
    )
    print(
        f"EXPECTED SECTIONS: "
        f"{sorted(evaluation.expected_sections)}"
    )
    print("#" * 80)

    # -----------------------------------------------------------------------
    # BM25
    # -----------------------------------------------------------------------

    bm25_results = bm25.search(
        evaluation.query,
        top_k=BM25_TOP_K,
        company_ticker=evaluation.company_filter,
    )

    print("\nBM25")

    for rank, result in enumerate(
        bm25_results,
        start=1,
    ):
        print_result(
            rank,
            result,
            "score",
            result.score,
        )

    bm25_company_hit, bm25_section_hit = evaluate_hits(
        bm25_results,
        evaluation.expected_companies,
        evaluation.expected_sections,
    )

    print(
        f"  Diagnostic company hit: "
        f"{'YES' if bm25_company_hit else 'NO'}"
    )

    print(
        f"  Diagnostic section hit: "
        f"{'YES' if bm25_section_hit else 'NO'}"
    )

    # -----------------------------------------------------------------------
    # Dense
    # -----------------------------------------------------------------------

    dense_results = dense.search(
        evaluation.query,
        top_k=DENSE_TOP_K,
        company_ticker=evaluation.company_filter,
    )

    print("\nDENSE")

    for rank, result in enumerate(
        dense_results,
        start=1,
    ):
        print_result(
            rank,
            result,
            "similarity",
            result.similarity_score,
        )

    dense_company_hit, dense_section_hit = evaluate_hits(
        dense_results,
        evaluation.expected_companies,
        evaluation.expected_sections,
    )

    print(
        f"  Diagnostic company hit: "
        f"{'YES' if dense_company_hit else 'NO'}"
    )

    print(
        f"  Diagnostic section hit: "
        f"{'YES' if dense_section_hit else 'NO'}"
    )

    # -----------------------------------------------------------------------
    # Hybrid
    # -----------------------------------------------------------------------

    hybrid_results = hybrid.search(
        evaluation.query,
        top_k=HYBRID_TOP_K,
        company_ticker=evaluation.company_filter,
    )

    print("\nHYBRID / RRF")

    for rank, result in enumerate(
        hybrid_results,
        start=1,
    ):
        print(
            f"  {rank}. "
            f"{result.chunk.id} | "
            f"{result.chunk.company_ticker} | "
            f"{result.chunk.section_name} | "
            f"RRF={result.rrf_score:.8f} | "
            f"DenseRank={result.dense_rank} | "
            f"BM25Rank={result.bm25_rank}"
        )

        print(
            f"     {result.chunk.text[:220]!r}"
        )

    hybrid_company_hit, hybrid_section_hit = evaluate_hits(
        hybrid_results,
        evaluation.expected_companies,
        evaluation.expected_sections,
    )

    print(
        f"  Diagnostic company hit: "
        f"{'YES' if hybrid_company_hit else 'NO'}"
    )

    print(
        f"  Diagnostic section hit: "
        f"{'YES' if hybrid_section_hit else 'NO'}"
    )


print("\n")
print("=" * 80)
print("RETRIEVAL QUALITY EVALUATION COMPLETE")
print("=" * 80)
print(
    "Review BM25 vs Dense vs Hybrid rankings manually before "
    "making any retrieval changes."
)