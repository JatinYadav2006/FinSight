# FinSight vs Naive Dense RAG Benchmark Report

- **Generated (UTC):** `2026-12-26T07:41:29.889087+00:00`
- **Model:** `gemini-2.5-flash`
- **Pinned Corpus SHA-256:** `2e8e77532f1dbee19f9934eccb118100f56cca7d11b4f5adc0513a25a80fbb22`
- **Corpus Chunks:** `1026`
- **top_k:** `8` | **delay_seconds:** `4.0` | **max_retries:** `3`
- **Questions Evaluated:** `30` (completed pairs: `60/60`)

## Accuracy & Grounding Comparison

| Metric | FinSight (Multi-Agent + Hybrid RRF) | Naive Dense RAG |
|---|---:|---:|
| Mean Company Coverage | 1.000 | 0.967 |
| Full Company Coverage Rate | 1.000 | 0.933 |
| Mean Key-Fact Recall | 0.735 | 0.626 |
| Mean Citation Accuracy | 0.686 | 0.616 |
| Overall Hallucination Rate | 0.203 | 0.302 |
| Numerical Hallucination Rate | 0.133 | 0.211 |
| Qualitative Hallucination Rate | 0.143 | 0.178 |
| Cross-Company Hallucination Rate | 0.000 | 0.000 |
| Mean Confidence Score | 0.700 | 0.656 |

## Performance & Cost Comparison

| Metric | FinSight (Multi-Agent + Hybrid RRF) | Naive Dense RAG |
|---|---:|---:|
| Mean Total Latency (ms) | 8734.17 | 3809.30 |
| p50 Total Latency (ms) | 7585.83 | 3455.32 |
| p95 Total Latency (ms) | 16510.17 | 7610.11 |
| Mean Retrieval Latency (ms) | 522.09 | 353.74 |
| Mean Generation Latency (ms) | 8209.82 | 3455.23 |
| Mean Tokens / Query | 9203.7 | 4683.5 |
| Total Tokens | 276110 | 140504 |
| Total Approximate Cost (USD) | $0.000000 | $0.000000 |

## Category Breakdown (Key-Fact Recall / Company Coverage)

| Category | N | FinSight Recall | Naive Recall | FinSight Cov | Naive Cov |
|---|---:|---:|---:|---:|---:|
| competitive | 4 | 0.650 | 0.537 | 1.000 | 1.000 |
| cross_company | 8 | 0.710 | 0.471 | 1.000 | 0.875 |
| fundamental | 5 | 0.820 | 0.820 | 1.000 | 1.000 |
| outlook | 4 | 0.812 | 0.875 | 1.000 | 1.000 |
| profitability | 4 | 0.804 | 0.588 | 1.000 | 1.000 |
| risk | 5 | 0.640 | 0.580 | 1.000 | 1.000 |
