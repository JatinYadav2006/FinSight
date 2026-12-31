# FinSight Benchmark Suite

This directory contains the 30-question evaluation benchmark comparing **FinSight** (deterministic Router + company-filtered Hybrid RRF + Research/Risk + Synthesis) against **Naive Dense RAG** (unfiltered top-8 dense retrieval + single LLM pass).

## Contents

- `questions.py` — 30 manually verified questions (`Q01`–`Q30`) grounded in the pinned SEC 10-K corpus:
  - 5 fundamental financial questions
  - 5 risk questions
  - 4 profitability questions
  - 4 forward-looking / business outlook questions
  - 4 competitive questions
  - 8 cross-company synthesis questions
- `manifest.py` & `corpus_manifest.json` — Pinned corpus fingerprint (`SHA-256` across all 1,026 indexed chunks and filing years) ensuring reproducible benchmark comparisons.
- `runner.py` — Executes both systems against the pinned corpus, evaluates outputs using `AnswerEvaluator`, and generates Markdown & JSON comparison tables under `benchmark/results/`.

## Running the Live Benchmark

Set a free-tier API key in `.env` (for example `GEMINI_API_KEY` or `GROQ_API_KEY`), then run:

```powershell
.\venv\Scripts\python.exe -m benchmark.runner
```

To run a quick subset first:

```powershell
.\venv\Scripts\python.exe -m benchmark.runner --limit 5
```
