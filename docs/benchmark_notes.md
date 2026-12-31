# FinSight Benchmark Notes (30-Question Live Evaluation)

This document records the live head-to-head evaluation comparing **FinSight** (deterministic Router + company-filtered Hybrid BM25/Dense RRF + Research/Risk/Synthesis agents) against **Naive Dense RAG** (unfiltered global top-8 dense retrieval + single LLM pass).

All metrics below trace directly to the saved raw artifacts in `benchmark/results/`:
- `benchmark/results/checkpoint.jsonl` (60/60 per-`(question_id, system)` raw records)
- `benchmark/results/latest_benchmark.json` (aggregated metrics & per-question scores)
- `benchmark/results/latest_benchmark.md` (rendered comparison tables)

---

## 1. Run Configuration

| Setting | Value |
|---|---|
| Evaluation date (UTC) | `2026-12-26T07:41:29.889087+00:00` |
| Model | `gemini-2.5-flash` (Google AI Studio free tier via OpenAI-compatible endpoint) |
| Corpus size | `1,026` chunks (`AAPL` 2025: 127; `GOOGL` 2026: 210; `META` 2026: 295; `MSFT` 2026: 197; `NVDA` 2026: 197) |
| Pinned corpus SHA-256 | `2e8e77532f1dbee19f9934eccb118100f56cca7d11b4f5adc0513a25a80fbb22` |
| `top_k` | `8` (per company for FinSight; global for Naive Dense RAG) |
| Pacing (`--delay-seconds`) | `4.0` seconds between consecutive system runs |
| Retry settings | `max_retries=3`, `retry_base_delay=1.0s`, `retry_max_delay=30.0s` |
| Questions evaluated | `30` (`60/60` completed pairs; 0 fatal failures) |
| Evaluation method | Deterministic `AnswerEvaluator` (no separate LLM judge) |

---

## 2. Head-to-Head Comparison

### Accuracy & Grounding

| Metric | FinSight (Multi-Agent + Hybrid RRF) | Naive Dense RAG |
|---|---:|---:|
| Mean Company Coverage | **1.000** | 0.967 |
| Full Company Coverage Rate | **1.000** | 0.933 |
| Mean Key-Fact Recall | **0.735** | 0.626 |
| Mean Citation Accuracy | **0.686** | 0.616 |
| Overall Hallucination Rate | **0.203** | 0.302 |
| Numerical Hallucination Rate | **0.133** | 0.211 |
| Qualitative Hallucination Rate | **0.143** | 0.178 |
| Cross-Company Hallucination Rate | 0.000 | 0.000 |
| Mean Confidence Score | **0.700** | 0.656 |

### Performance & Cost

| Metric | FinSight (Multi-Agent + Hybrid RRF) | Naive Dense RAG |
|---|---:|---:|
| Mean Total Latency (ms) | 8734.17 | **3809.30** |
| p50 Total Latency (ms) | 7585.83 | **3455.32** |
| p95 Total Latency (ms) | 16510.17 | **7610.11** |
| Mean Retrieval Latency (ms) | 522.09 | **353.74** |
| Mean Generation Latency (ms) | 8209.82 | **3455.23** |
| Mean Tokens / Query | 9203.7 | **4683.5** |
| Total Tokens (30 queries) | 276110 | **140504** |
| Total Approximate Cost (USD) | $0.000000 | $0.000000 |

*(Note: Both systems report `$0.000000` because `gemini-2.5-flash` was evaluated on the free tier.)*

### Category Breakdown (Key-Fact Recall / Company Coverage)

| Category | N | FinSight Recall | Naive Recall | FinSight Cov | Naive Cov |
|---|---:|---:|---:|---:|---:|
| `competitive` | 4 | **0.650** | 0.537 | 1.000 | 1.000 |
| `cross_company` | 8 | **0.710** | 0.471 | **1.000** | 0.875 |
| `fundamental` | 5 | 0.820 | 0.820 | 1.000 | 1.000 |
| `outlook` | 4 | 0.812 | **0.875** | 1.000 | 1.000 |
| `profitability` | 4 | **0.804** | 0.588 | 1.000 | 1.000 |
| `risk` | 5 | **0.640** | 0.580 | 1.000 | 1.000 |

---

## 3. Trade-Offs & Honest Assessment

### Where FinSight Wins
- **Cross-company synthesis (`cross_company`, N=8):** FinSight achieved **0.710 recall** and **1.000 company coverage** vs. Naive Dense RAG's **0.471 recall** and **0.875 coverage** (+0.239 recall).
  - On **`Q26`** (*Compare Microsoft's and NVIDIA's AI platform strategies*), Naive Dense RAG retrieved zero Microsoft chunks (`missing_companies=['MSFT']`, `cov=0.50`, `recall=0.40`). FinSight covered both (`cov=1.00`, `recall=0.80`, `cit=0.80`).
  - On **`Q28`** (*Compare 2025 revenue, operating income, and R&D across Alphabet and Meta*), Naive Dense RAG retrieved zero Meta chunks (`missing_companies=['META']`, `cov=0.50`, `recall=0.40`). FinSight achieved `cov=1.00` and **`recall=1.00`**.
- **Profitability (+0.216 recall), competitive (+0.113), and risk (+0.060):** Company-scoped hybrid retrieval and Item 1A prioritization consistently surfaced financial tables and risk disclosures that global dense search diluted or missed.
- **Lower hallucination rate & higher citation accuracy:** FinSight reduced overall hallucination rate from `0.302` to **`0.203`** (-9.9 pts) and improved citation accuracy from `0.616` to **`0.686`**.

### Where Naive Dense RAG Wins
- **Latency:** Naive Dense RAG is **2.29× faster** at mean latency (`3.81s` vs. `8.73s`), `p50` (`3.46s` vs. `7.59s`), and `p95` (`7.61s` vs. `16.51s`), because it makes a single LLM call instead of 2–3 sequential calls.
- **Token efficiency:** Naive Dense RAG consumes **~49% fewer tokens** (`4,683.5` vs. `9,203.7` mean tokens/query).
- **Single-company `outlook` (`0.875` vs. `0.812` recall) & `fundamental` (`0.820` tie):** When a single company is queried for straightforward narrative outlook or headline revenue numbers, unfiltered semantic search already finds the right chunks with less overhead.

---

## 4. Concrete Failure Modes Observed

1. **Deterministic citation-accuracy false negatives (`Q14`, `Q27`):**
   - On `Q14` (Alphabet 2025 segment operating income/loss) and `Q27` (Apple vs. Meta regulatory risks), FinSight achieved **`recall=0.80`** and **`cov=1.00`**, yet deterministic `citation_accuracy` scored **`0.00`**.
   - Cause: In deterministic mode, exact quote substring mismatches and strict lexical-overlap thresholds penalize valid paraphrased answers and table-derived figures (e.g., negative numbers rendered as `$(7,515)` in SEC tables).
2. **Multi-step summarization loss on risk questions (`Q07`, `Q24`):**
   - On `Q07` (Microsoft AI risks), FinSight scored `recall=0.25` / `cit=0.14` vs. Naive's `recall=0.75` / `cit=1.00`. On `Q24` (Apple vs. NVIDIA supply-chain risks), FinSight scored `recall=0.25` vs. Naive's `0.50`.
   - Cause: Two-stage summarization (`RiskAgent` -> `SynthesisAgent`) occasionally abstracts away specific filing phrases (such as exact risk terms like `"lead times"` or `"reputational"`) into broader category summaries, reducing both key-fact recall and lexical overlap.
3. **Token spikes on multi-company synthesis (`Q23`, `Q30`):**
   - Because FinSight runs per-company retrieval (`top_k=8` per company) before specialist and synthesis calls, `Q23` (2 companies) reached `16,389` tokens (`13.9s`) and `Q30` (3 companies: `MSFT`, `GOOGL`, `META`) reached `19,035` tokens (`16.6s`). Task 1's cited-only trimming in `SynthesisAgent` already cut single-company `Q01` tokens from `11,118` (pre-Task 1 UI run) down to `6,069` (-45%).

---

## 5. Reproducing or Resuming This Run

Resume from `benchmark/results/checkpoint.jsonl` (default):

```powershell
.\venv\Scripts\python.exe -m benchmark.runner --resume --delay-seconds 4
```

Run a clean 30-question evaluation from scratch:

```powershell
.\venv\Scripts\python.exe -m benchmark.runner --fresh --delay-seconds 4
```

Smoke test a slice (`Q01`–`Q02`):

```powershell
.\venv\Scripts\python.exe -m benchmark.runner --fresh --start-idx 0 --limit 2 --delay-seconds 4
```

---

## 6. Targeted Ablations & Post-Benchmark Fixes

The original 30/30 headline tables above remain pinned to the unmodified `benchmark/results/` artifacts (`checkpoint.jsonl`, `latest_benchmark.json`, `latest_benchmark.md`). Subsequent targeted fixes and ablations were evaluated separately (no original artifact was overwritten).

### A. Conservative Deterministic Evaluator Hardening (`src/evaluation/evaluator.py`)

**Changes applied (without lowering `min_lexical_overlap=0.25`):**
- Added typographic/financial formatting normalization (`$`, `€`, `£`, commas, spaces after currency and before `%`, curly quotes/dashes, decimal trailing zeros such as `71.10` ↔ `71.1`).
- Added parenthetical negative equivalence (`$(7,515)` / `(7,515)` ↔ `-$7,515` / `-7515`) with strict sign safety (a negative claim such as `-13910` cannot match positive `13,910`).
- Added `ClaimSupportStatus.NEEDS_MANUAL_REVIEW` and `CitationEvaluation.needs_manual_review` (`CategoryMetrics.manual_review_count`) so low-overlap paraphrases with valid numbers and no fabricated quotes are flagged for review instead of auto-marked supported.

**Offline re-evaluation of `Q14` and `Q27` (zero LLM quota, verified against `data/chroma/` source chunks):**

| Question | Original (`checkpoint.jsonl`) | Hardened Offline Re-eval | Verdict |
|---|---:|---:|---|
| `Q14` | `cit=0.000`, `hall=1.000` | **`cit=1.000`, `hall=0.000`** | True false negative (`GOOGL_2026_Item_7_018` uses `(7,515)` and `GOOGL_2026_Item_7_010` uses `32 %`). |
| `Q27` | `cit=0.000`, `hall=1.000` | **`cit=0.400`, `hall=0.000`** | True false negative on missing-number/formatting (`EUR €1.2 billion`, etc.); **3/5 attached citations still failed `min_lexical_overlap=0.25`** and remain uncredited / flagged rather than auto-approved. |

### B. Risk-Terminology Prompt Updates *(Provisional)*

Updated `_RISK_SYSTEM_PROMPT` (`src/agents/risk.py`) and `_SYNTHESIS_SYSTEM_PROMPT` (`src/agents/synthesis.py`) to preserve named risks, regulatory frameworks, operational terms (e.g., `"lead times"`, `"reputational harm"`, `"export controls"`), and quantitative figures without forcing copy-paste prose.

- **Status: Provisional.** On single-company `Q07` (`top_k=8` unchanged), citation accuracy improved (`0.143 → 0.500`) with recall flat (`0.25`). On multi-company `Q24`, the prompt change was tested **simultaneously** with `dynamic_top_k`, so the recall gain cannot yet be cleanly isolated from the `top_k` change.

### C. Dynamic `top_k` Scaling (`1 → 8`, `2 → 5`, `3+ → 4`) — Negative Ablation

Evaluated separately on `Q07`, `Q23`, `Q24`, and `Q30` (`benchmark/results/experiment_q07_q23_q24_q30/results.json`, `--delay-seconds 4`):

| Question | Companies (`top_k`) | Recall (Before → After) | Cov | Cit Acc (Before → After) | Latency ms (Before → After) | Tokens (Before → After) |
|---|---:|---:|---:|---:|---:|---:|
| `Q07` | 1 (`8 → 8`) | `0.25 → 0.25` | `1.0 → 1.0` | `0.143 → 0.500` | `6138 → 7484` (+22%) | `9215 → 9799` (+6%) |
| `Q23` | 2 (`8 → 5`) | `0.80 → 0.20` | `1.0 → 1.0` | `0.750 → 0.500` | `13911 → 5656` (-59%) | `16389 → 9400` (-43%) |
| `Q24` | 2 (`8 → 5`) | `0.25 → 0.75` | `1.0 → 1.0` | `0.571 → 0.333` | `17775 → 7250` (-59%) | `13662 → 10678` (-22%) |
| `Q30` | 3 (`8 → 4`) | `0.60 → 0.20` | `1.0 → 1.0` | `0.778 → 0.111` | `16605 → 7852` (-53%) | `19035 → 12393` (-35%) |

**Offline root-cause diagnosis (from `checkpoint.jsonl` rank positions vs. `results.json`, zero LLM calls):**
- **`Q23` (`0.80 → 0.20`, Retrieval Loss):** Both headline revenue chunks sat at **rank #6** in the baseline `top_k=8` run (`MSFT_2026_Item_7_001` with `$214.4 billion` / `41%`, and `GOOGL_2026_Item_7_013` with `$58,705M`). Cutting `top_k` from `8 → 5` clipped both chunks out before generation. Only `15.5` (from `GOOGL_2026_Item_7_014`) survived (`1/5 = 0.20`).
- **`Q30` (`0.60 → 0.20`, Mixed Retrieval + Summarization Loss):** `GOOGL_2026_Item_1_007` (containing `Gemini`) sat at **rank #6** and was clipped by `top_k=4` (retrieval loss). Meanwhile `MSFT_2026_Item_7_001` (rank #4, `Copilot`) stayed inside the `top_k=4` window, yet `Copilot` was omitted during synthesis (summarization loss), leaving only `superintelligence` (`1/5 = 0.20`). *(Note: `GOOGL_2026_Item_7_013` and `META_2026_Item_7_024` were outside top-8 in the baseline as well.)*
- **`Q24` (`0.25 → 0.75` recall, `0.571 → 0.333` cit acc):** Both key chunks stayed inside `top_k=5` (`AAPL_2025_Item_1A_002` at rank #4, `NVDA_2026_Item_1A_005` at rank #3). The tightened prompt restored `outsourcing`, `tariffs`, and `lead times` (only the plural substring `"export controls"` missed because the answer wrote `"export control restrictions"`). Because `results.json` did not persist per-claim citation verdicts, the exact per-claim cause of the `citation_accuracy` drop is not logged directly—though it is consistent with the longer, multi-sentence synthesis reducing per-chunk lexical overlap under strict deterministic matching.

**Decision & takeaway:**
- `dynamic_top_k` has been **reverted to opt-in (`dynamic_top_k=False` by default)** in `FinSightPipeline` while keeping `resolve_dynamic_top_k(...)` available for gentler future experiments (e.g., `2 → 6–7`, `3+ → 6`).
- **Key lesson:** `100%` company coverage (`cov=1.0`) alone does **not** guarantee sufficient evidence—both `Q23` and `Q30` maintained `cov=1.0` while suffering severe recall drops when rank-#6 headline chunks were truncated.
