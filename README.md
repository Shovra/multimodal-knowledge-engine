# Multimodal Enterprise Knowledge Engine with Claim-Level Verification

Layout-aware document search and synthesis engine built for complex, table-heavy PDFs. Every answer is gated by a cross-encoder relevance threshold, verified sentence-by-sentence with a Natural Language Inference (NLI) model, and audited with per-stage latency traces.

## Architecture

1. **Incremental Layout Parsing (`src/ingestion/parser.py`)**: Parses multi-column PDFs and structured tables via Docling with SHA-256 manifest hashing to skip unchanged files.
2. **Structure-Aware Chunking (`src/retrieval/chunker.py`)**: Preserves section headings and keeps extracted tables intact as atomic chunks with page metadata.
3. **Hybrid Retrieval (`src/retrieval/index.py`)**: Combines dense (`BAAI/bge-small-en-v1.5`) and sparse BM25 (`Qdrant/bm25`) vectors with Reciprocal Rank Fusion (RRF) in Qdrant (local disk or server via `QDRANT_URL`).
4. **Cross-Encoder Reranking & Refusal Gating (`src/retrieval/reranker.py`)**: Scores `(query, chunk)` pairs jointly using `cross-encoder/ms-marco-MiniLM-L-6-v2` and refuses out-of-domain queries below a calibrated logit threshold.
5. **Claim-Level Verification (`src/verification/nli.py`)**: Splits answers into atomic claims and scores each against cited evidence with `cross-encoder/nli-MiniLM2-L6-H768` (`supported`, `contradicted`, `unsupported`).
6. **Serving & Observability (`src/api/`)**: FastAPI `/query` and `/health` endpoints with extractive fallback or OpenAI-compatible LLM synthesis and structured JSONL trace logging (`logs/traces.jsonl`).

## Retrieval Ablation Results (Starter Golden Set)

| Pipeline Config | Chunks | Doc Recall@5 | Evidence Recall@5 | MRR@5 | Trap Top-1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Naive Fixed Chunking + Dense | 151 | 1.00 | 1.00 | 0.69 | 0.604 |
| Structure-Aware + Dense | 102 | 1.00 | 1.00 | 1.00 | 0.621 |
| Structure-Aware + Hybrid (RRF) | 102 | 1.00 | 1.00 | 0.88 | 0.611 |

**Key Engineering Findings:**
- Keeping tables atomic raised `MRR@5` from `0.69` to `1.00` while reducing total index size by 32%.
- Bi-encoder/RRF scores alone cannot reject unanswerable traps (`0.604-0.621`), motivating the cross-encoder logit refusal gate and NLI verification layer.

## Quickstart (Local)

```powershell
python -m src.ingestion.pipeline
python -m evals.run_retrieval_eval
python -m evals.run_verification_eval
python -m pytest tests -v
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

## Quickstart (Docker Compose)

```powershell
docker compose up --build
```

## Optional LLM Synthesis

Set these environment variables (or place them in `.env`) to switch from offline extractive synthesis to any OpenAI-compatible local or cloud LLM:

```env
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=local
LLM_MODEL=qwen2.5:7b
```
