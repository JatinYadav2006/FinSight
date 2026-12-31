from src.ingestion.edgar_client import EDGARClient
from src.ingestion.document_cleaner import DocumentCleaner
from src.ingestion.section_extractor import SectionExtractor
from src.ingestion.chunker import Chunker

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever


TICKERS = ["AAPL", "META", "GOOGL"]

client = EDGARClient()
cleaner = DocumentCleaner()
extractor = SectionExtractor()
chunker = Chunker()

all_chunks = []

for ticker in TICKERS:
    print(f"Processing {ticker}...")

    raw = client.get_latest_10k(ticker)
    clean = cleaner.clean(raw)
    sections = extractor.extract(clean)

    for section in sections:
        all_chunks.extend(chunker.chunk(section))


bm25 = BM25Retriever(all_chunks)
dense = DenseRetriever()

hybrid = HybridRetriever(
    bm25_retriever=bm25,
    dense_retriever=dense,
)


checks = [
    (
        "AAPL",
        "What was Apple's net sales in 2025?",
    ),
    (
        None,
        "Compare advertising businesses across Meta and Google",
    ),
]


for ticker, query in checks:
    print("\n" + "=" * 100)
    print(f"QUERY: {query}")
    print(f"FILTER: {ticker}")
    print("=" * 100)

    results = hybrid.search(
        query,
        top_k=15,
        company_ticker=ticker,
    )

    for result in results:
        chunk = result.chunk

        print(
            f"\n{result.rrf_rank}. "
            f"{chunk.id} | "
            f"{chunk.company_ticker} | "
            f"{chunk.section_name}"
        )

        print(
            f"RRF={result.rrf_score:.8f} "
            f"DenseRank={result.dense_rank} "
            f"BM25Rank={result.bm25_rank}"
        )

        print(chunk.text[:1200])