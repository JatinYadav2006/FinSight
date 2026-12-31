"""
Quantitative retrieval evaluation for FinSight.

Compares:
    BM25
    Dense
    Hybrid / RRF

Metrics:
    Hit@1
    Recall@8
    MRR

Additional diagnostics:
    - exact gold chunks retrieved
    - missing gold chunks
    - underlying BM25/Dense ranks for missing gold chunks
    - underlying Hybrid/RRF ranks for missing gold chunks
    - cross-company coverage

Important:
    This is a small diagnostic benchmark over manually verified gold
    evidence chunks. It is not a statistically significant benchmark.

Evaluation protocol:
    - BM25 retrieves top 15 candidates
    - Dense retrieves top 15 candidates
    - Hybrid fuses those candidates
    - Final evaluation metrics are calculated on the top 8 results
"""

from __future__ import annotations

from dataclasses import dataclass

from retrieval_gold import GOLD_CHUNKS

from src.ingestion.edgar_client import EDGARClient
from src.ingestion.document_cleaner import DocumentCleaner
from src.ingestion.section_extractor import SectionExtractor
from src.ingestion.chunker import Chunker

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever


# ---------------------------------------------------------------------------
# Configuration.
# ---------------------------------------------------------------------------

TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "GOOGL",
    "META",
]

# Final evaluation depth.
TOP_K = 8

# Candidate depth used by each retrieval system.
CANDIDATE_K = 15


# ---------------------------------------------------------------------------
# Metric accumulator.
# ---------------------------------------------------------------------------

@dataclass
class MetricTotals:
    hit_at_1: int = 0
    recall_at_8: float = 0.0
    mrr: float = 0.0


# ---------------------------------------------------------------------------
# Metric calculation.
# ---------------------------------------------------------------------------

def evaluate_result(
    result_ids: list[str],
    gold_ids: set[str],
) -> tuple[int, float, float]:
    """
    Evaluate a ranked result list against a gold set.

    Returns:
        hit_at_1:
            1 if the first result is a gold chunk, otherwise 0.

        recall_at_8:
            Fraction of gold chunks present in the supplied result list.

        reciprocal_rank:
            Reciprocal rank of the first relevant result.
            0.0 if no relevant result is present.
    """

    if not gold_ids:
        raise ValueError("Gold set must not be empty.")

    hit_at_1 = int(
        bool(result_ids)
        and result_ids[0] in gold_ids
    )

    retrieved_gold_ids = set(result_ids) & gold_ids

    recall = (
        len(retrieved_gold_ids) / len(gold_ids)
    )

    reciprocal_rank = 0.0

    for rank, result_id in enumerate(
        result_ids,
        start=1,
    ):
        if result_id in gold_ids:
            reciprocal_rank = 1.0 / rank
            break

    return hit_at_1, recall, reciprocal_rank


# ---------------------------------------------------------------------------
# Chunk/company helpers.
# ---------------------------------------------------------------------------

def company_from_chunk_id(chunk_id: str) -> str:
    """
    Current chunk ID format begins with the company ticker.
    """
    return chunk_id.split("_")[0]


def company_coverage(
    result_ids: list[str],
    gold_ids: set[str],
) -> tuple[set[str], set[str]]:
    """
    Return:

        covered companies
        missing companies

    A company counts as covered only when at least one gold chunk
    from that company appears in the retrieved results.
    """

    required_companies = {
        company_from_chunk_id(chunk_id)
        for chunk_id in gold_ids
    }

    retrieved_gold = set(result_ids) & gold_ids

    covered_companies = {
        company_from_chunk_id(chunk_id)
        for chunk_id in retrieved_gold
    }

    missing_companies = (
        required_companies - covered_companies
    )

    return covered_companies, missing_companies


# ---------------------------------------------------------------------------
# Rank diagnostics.
# ---------------------------------------------------------------------------

def print_missing_gold_ranks(
    gold_ids: set[str],
    results,
    *,
    label: str,
) -> None:
    """
    For every gold chunk missing from the final top-8 results,
    show where it appeared in the underlying candidate ranking.

    `results` should contain the full candidate list, which in this
    evaluation is top-15 for BM25 and Dense.
    """

    result_ranks = {
        result.chunk.id: result.rank
        for result in results
    }

    final_result_ids = {
        result.chunk.id
        for result in results[:TOP_K]
    }

    missing = gold_ids - final_result_ids

    if not missing:
        return

    print(f"  Missing gold rank diagnostics ({label}):")

    for chunk_id in sorted(missing):
        rank = result_ranks.get(chunk_id)

        if rank is None:
            print(f"    - {chunk_id}: absent")
        else:
            print(f"    - {chunk_id}: rank={rank}")


def print_hybrid_gold_ranks(
    gold_ids: set[str],
    results,
) -> None:
    """
    For every gold chunk missing from the final top-8 Hybrid results,
    show its rank in the full Hybrid/RRF candidate ranking.
    """

    result_ranks = {
        result.chunk.id: result.rrf_rank
        for result in results
    }

    final_result_ids = {
        result.chunk.id
        for result in results[:TOP_K]
    }

    missing = gold_ids - final_result_ids

    if not missing:
        return

    print("  Missing gold rank diagnostics (Hybrid):")

    for chunk_id in sorted(missing):
        rank = result_ranks.get(chunk_id)

        if rank is None:
            print(f"    - {chunk_id}: absent")
        else:
            print(f"    - {chunk_id}: hybrid_rank={rank}")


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
# Build retrieval systems.
# ---------------------------------------------------------------------------

print("\nBuilding retrievers...")

bm25 = BM25Retriever(all_chunks)

dense = DenseRetriever()

hybrid = HybridRetriever(
    bm25_retriever=bm25,
    dense_retriever=dense,
)

print("Retrievers ready.")


# ---------------------------------------------------------------------------
# Metric accumulators.
# ---------------------------------------------------------------------------

totals = {
    "BM25": MetricTotals(),
    "Dense": MetricTotals(),
    "Hybrid": MetricTotals(),
}

comparison_queries = 0

comparison_coverage = {
    "BM25": 0,
    "Dense": 0,
    "Hybrid": 0,
}


# ---------------------------------------------------------------------------
# Evaluate each query.
# ---------------------------------------------------------------------------

for query, gold_ids in GOLD_CHUNKS.items():

    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    # -----------------------------------------------------------------------
    # Infer company filter.
    #
    # Single-company gold sets are filtered to that company.
    # Multi-company gold sets are queried globally.
    # -----------------------------------------------------------------------

    tickers_in_gold = {
        company_from_chunk_id(chunk_id)
        for chunk_id in gold_ids
    }

    company_filter = (
        next(iter(tickers_in_gold))
        if len(tickers_in_gold) == 1
        else None
    )

    is_comparison = len(tickers_in_gold) > 1

    if is_comparison:
        comparison_queries += 1

    print(
        f"Company filter: {company_filter}"
    )

    print(
        "Gold chunks:"
    )

    for gold_id in sorted(gold_ids):
        print(f"  - {gold_id}")

    # -----------------------------------------------------------------------
    # BM25
    #
    # Retrieve top 15 so the diagnostic can tell us whether a gold chunk
    # landed at ranks 9-15 rather than simply saying "missing".
    # -----------------------------------------------------------------------

    bm25_results = bm25.search(
        query,
        top_k=CANDIDATE_K,
        company_ticker=company_filter,
    )

    # Metrics remain Recall@8 / Hit@1 / MRR over the first 8.
    bm25_ids = [
        result.chunk.id
        for result in bm25_results[:TOP_K]
    ]

    bm25_metrics = evaluate_result(
        bm25_ids,
        gold_ids,
    )

    totals["BM25"].hit_at_1 += bm25_metrics[0]
    totals["BM25"].recall_at_8 += bm25_metrics[1]
    totals["BM25"].mrr += bm25_metrics[2]

    bm25_retrieved_gold = (
        set(bm25_ids) & gold_ids
    )

    bm25_missing_gold = (
        gold_ids - set(bm25_ids)
    )

    bm25_covered, bm25_missing_companies = (
        company_coverage(
            bm25_ids,
            gold_ids,
        )
    )

    print("\nBM25")
    print(
        f"  Hit@1: {bm25_metrics[0]}"
    )
    print(
        f"  Recall@8: {bm25_metrics[1]:.3f}"
    )
    print(
        f"  MRR: {bm25_metrics[2]:.3f}"
    )

    print(
        "  Retrieved gold:"
    )

    for chunk_id in sorted(bm25_retrieved_gold):
        print(f"    + {chunk_id}")

    print(
        "  Missing gold:"
    )

    for chunk_id in sorted(bm25_missing_gold):
        print(f"    - {chunk_id}")

    if is_comparison:
        print(
            f"  Company coverage: "
            f"{sorted(bm25_covered)}"
        )

        print(
            f"  Missing companies: "
            f"{sorted(bm25_missing_companies)}"
        )

        if not bm25_missing_companies:
            comparison_coverage["BM25"] += 1

    # -----------------------------------------------------------------------
    # Dense
    #
    # Retrieve top 15 for rank diagnostics, but calculate the metrics on
    # the first 8.
    # -----------------------------------------------------------------------

    dense_results = dense.search(
        query,
        top_k=CANDIDATE_K,
        company_ticker=company_filter,
    )

    dense_ids = [
        result.chunk.id
        for result in dense_results[:TOP_K]
    ]

    dense_metrics = evaluate_result(
        dense_ids,
        gold_ids,
    )

    totals["Dense"].hit_at_1 += dense_metrics[0]
    totals["Dense"].recall_at_8 += dense_metrics[1]
    totals["Dense"].mrr += dense_metrics[2]

    dense_retrieved_gold = (
        set(dense_ids) & gold_ids
    )

    dense_missing_gold = (
        gold_ids - set(dense_ids)
    )

    dense_covered, dense_missing_companies = (
        company_coverage(
            dense_ids,
            gold_ids,
        )
    )

    print("\nDense")
    print(
        f"  Hit@1: {dense_metrics[0]}"
    )
    print(
        f"  Recall@8: {dense_metrics[1]:.3f}"
    )
    print(
        f"  MRR: {dense_metrics[2]:.3f}"
    )

    print(
        "  Retrieved gold:"
    )

    for chunk_id in sorted(dense_retrieved_gold):
        print(f"    + {chunk_id}")

    print(
        "  Missing gold:"
    )

    for chunk_id in sorted(dense_missing_gold):
        print(f"    - {chunk_id}")

    if is_comparison:
        print(
            f"  Company coverage: "
            f"{sorted(dense_covered)}"
        )

        print(
            f"  Missing companies: "
            f"{sorted(dense_missing_companies)}"
        )

        if not dense_missing_companies:
            comparison_coverage["Dense"] += 1

    # -----------------------------------------------------------------------
    # Underlying candidate diagnostics for BM25 and Dense.
    # -----------------------------------------------------------------------

    print_missing_gold_ranks(
        gold_ids,
        bm25_results,
        label="BM25 top-15",
    )

    print_missing_gold_ranks(
        gold_ids,
        dense_results,
        label="Dense top-15",
    )

    # -----------------------------------------------------------------------
    # Hybrid / RRF
    #
    # Request top 15 fused results so that if a gold chunk falls outside
    # the final top 8, we can see its Hybrid/RRF rank.
    # -----------------------------------------------------------------------

    hybrid_results = hybrid.search(
        query,
        top_k=CANDIDATE_K,
        company_ticker=company_filter,
    )

    hybrid_ids = [
        result.chunk.id
        for result in hybrid_results[:TOP_K]
    ]

    hybrid_metrics = evaluate_result(
        hybrid_ids,
        gold_ids,
    )

    totals["Hybrid"].hit_at_1 += hybrid_metrics[0]
    totals["Hybrid"].recall_at_8 += hybrid_metrics[1]
    totals["Hybrid"].mrr += hybrid_metrics[2]

    hybrid_retrieved_gold = (
        set(hybrid_ids) & gold_ids
    )

    hybrid_missing_gold = (
        gold_ids - set(hybrid_ids)
    )

    hybrid_covered, hybrid_missing_companies = (
        company_coverage(
            hybrid_ids,
            gold_ids,
        )
    )

    print("\nHybrid")
    print(
        f"  Hit@1: {hybrid_metrics[0]}"
    )
    print(
        f"  Recall@8: {hybrid_metrics[1]:.3f}"
    )
    print(
        f"  MRR: {hybrid_metrics[2]:.3f}"
    )

    print(
        "  Retrieved gold:"
    )

    for chunk_id in sorted(hybrid_retrieved_gold):
        print(f"    + {chunk_id}")

    print(
        "  Missing gold:"
    )

    for chunk_id in sorted(hybrid_missing_gold):
        print(f"    - {chunk_id}")

    if is_comparison:
        print(
            f"  Company coverage: "
            f"{sorted(hybrid_covered)}"
        )

        print(
            f"  Missing companies: "
            f"{sorted(hybrid_missing_companies)}"
        )

        if not hybrid_missing_companies:
            comparison_coverage["Hybrid"] += 1

    # -----------------------------------------------------------------------
    # Hybrid rank diagnostics.
    # -----------------------------------------------------------------------

    print_hybrid_gold_ranks(
        gold_ids,
        hybrid_results,
    )


# ---------------------------------------------------------------------------
# Aggregate metrics.
# ---------------------------------------------------------------------------

query_count = len(GOLD_CHUNKS)

print("\n")
print("=" * 80)
print("AGGREGATE RETRIEVAL METRICS")
print("=" * 80)

for name, metrics in totals.items():

    hit_at_1 = metrics.hit_at_1 / query_count
    recall_at_8 = metrics.recall_at_8 / query_count
    mrr = metrics.mrr / query_count

    print(f"\n{name}")
    print(f"  Hit@1:    {hit_at_1:.3f}")
    print(f"  Recall@8: {recall_at_8:.3f}")
    print(f"  MRR:      {mrr:.3f}")


# ---------------------------------------------------------------------------
# Comparison-query coverage.
# ---------------------------------------------------------------------------

print("\n")
print("=" * 80)
print("CROSS-COMPANY COVERAGE")
print("=" * 80)

if comparison_queries == 0:
    print("No cross-company queries found.")
else:
    print(
        f"Comparison queries: {comparison_queries}"
    )

    for name in (
        "BM25",
        "Dense",
        "Hybrid",
    ):
        covered = comparison_coverage[name]

        print(
            f"{name}: "
            f"{covered}/{comparison_queries} "
            f"queries covered all required companies"
        )


# ---------------------------------------------------------------------------
# Complete.
# ---------------------------------------------------------------------------

print("\n")
print("=" * 80)
print("RETRIEVAL METRICS EVALUATION COMPLETE")
print("=" * 80)