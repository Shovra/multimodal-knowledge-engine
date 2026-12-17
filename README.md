# Multimodal Enterprise Knowledge Engine with Claim-Level Verification

Layout-aware enterprise document search and grounded synthesis engine built for complex, table-heavy PDFs. Every response is gated by a calibrated cross-encoder relevance threshold, verified sentence-by-sentence with a Natural Language Inference (NLI) model using contextual document headers, and audited via structured per-stage latency traces.

## Architecture

1. **Incremental Layout Parsing (`src/ingestion/parser.py`)**: Extracts multi-column PDFs and structured tables via Docling with SHA-256 manifest hashing to skip unchanged files.
2. **Structure-Aware Contextual Chunking (`src/retrieval/chunker.py`)**: Preserves section headings, keeps extracted tables intact as atomic chunks with page metadata, and attaches document-level title/abstract context (`doc_context`) to resolve cross-section coreferences.
3. **Hybrid Retrieval (`src/retrieval/index.py`)**: Combines dense (`BAAI/bge-small-en-v1.5`) and sparse BM25 (`Qdrant/bm25`) vectors with Reciprocal Rank Fusion (RRF) in Qdrant (embedded disk mode or server mode via `QDRANT_URL`).
4. **Cross-Encoder Reranking & Refusal Gating (`src/retrieval/reranker.py`)**: Jointly scores `(query, chunk)` pairs with `cross-encoder/ms-marco-MiniLM-L-6-v2` and refuses out-of-domain queries below a calibrated logit threshold (`min_rerank_logit=0.0`).
5. **Claim-Level NLI Verification (`src/verification/nli.py`)**: Splits answers into atomic claims, normalizes parser artifacts (HTML comments, escaped Markdown underscores, numeric commas), linearizes table rows, and verifies each claim against contextual evidence spans using `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`.
6. **Serving & Observability (`src/api/`)**: FastAPI `/query` and `/health` endpoints supporting offline extractive synthesis or any OpenAI-compatible LLM with graceful fallback, per-stage millisecond timings, and JSONL audit logging (`logs/traces.jsonl`).

---

## Empirical Evaluation (10 AI Systems Papers, 34 Golden Queries)

Evaluated across 10 research papers (`attention_2017`, `doclaynet_2022`, `bert_2018`, `rag_2020`, `lora_2021`, `flashattention_2022`, `llama_2023`, `qlora_2023`, `dpo_2023`, `vllm_2023`) and 34 golden queries spanning single-hop lookups, table reasoning, cross-document multi-hop comparisons, and 8 unanswerable traps (including 7 in-domain version near-misses such as Llama 4, FlashAttention-3, and GPT-5 LoRA).

### 1. Retrieval & Reranking Ablation

| Pipeline Config | Chunks | Doc Recall@5 | Evidence Recall@5 | MRR@5 | Trap Score |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Naive Fixed Chunking + Dense | 1,267 | 0.96 | 0.96 | 0.88 | 0.726 (cos) |
| Structure-Aware + Dense | 873 | 1.00 | 0.96 | 0.88 | 0.722 (cos) |
| Structure-Aware + Hybrid (RRF) | 873 | 1.00 | 1.00 | 0.89 | 0.580 (RRF) |
| **Structure-Aware + Hybrid + Rerank** | **873** | **1.00** | **1.00** | **0.94** | **-3.35 (logit)** |

- **Atomic tables + structure-aware chunking** cut index size by **31%** (1,267 to 873 chunks) while reaching `1.00` Document Recall@5.
- **Hybrid dense + BM25 (RRF)** was the only first-stage retriever to reach `1.00` Evidence Recall@5; cross-encoder reranking lifted `MRR@5` from `0.89` to **`0.94`** and separated answerable queries (`+5.53` avg logit) from unanswerable traps (`-3.35` avg logit).

### 2. Refusal Gate Calibration Sweep (26 Answerable + 8 Traps)

| `min_rerank_logit` | Refusal Acc | False Refusals | Trap Leaks |
| ---: | ---: | ---: | ---: |
| -1.0 | 0.91 | 0 | 3 |
| **+0.0 (default)** | **0.91** | **0** | **3** |
| +1.0 | 0.91 | 1 | 2 |
| +2.0 | 0.88 | 2 | 2 |
| +3.0 | 0.88 | 4 | 0 |

All 3 trap leaks at `0.0` were in-domain version near-misses (`Llama 4` at `+2.90`, `FlashAttention-3` at `+2.47`, `GPT-5 LoRA` at `+0.59`) sharing heavy lexical overlap with older indexed papers. Setting `min_rerank_logit=0.0` maximizes recall with zero false refusals, while `+3.0` eliminates all trap leaks when strict precision is prioritized.

### 3. Claim-Level NLI Verification Progression

| Verification Iteration | Stress Test Acc | Key Finding |
| :--- | ---: | :--- |
| `nli-MiniLM2-L6-H768` (raw chunk/span) | 1/4 | Premise dilution + weak numerical reasoning |
| `DeBERTa-v3-base-mnli-fever-anli` (normalized, no context) | 2/4 | Fixed `doclaynet_2022` (`0.98` entail / `1.00` contra); failed `q001` coreference |
| `DeBERTa-v3` + Contextual Headers + Unescaping (chunk) | 4/4 | Passed all 4, but cited wrong doc (`dpo_2023`) on `q001` contradiction |
| **`DeBERTa-v3` + Contextual Headers + Unescaping (span)** | **4/4** | **Exact citation (`attention_2017`, `doclaynet_2022`) at `0.83-1.00` confidence** |

### 4. End-to-End Faithfulness & CPU Latency Optimization (Extractive Mode)

| Configuration | Mean Claim Support | Fully Grounded | NLI p50 | NLI p95 |
| :--- | ---: | ---: | ---: | ---: |
| Unoptimized (`max_spans=12`, `window=3`) | 0.81 | 0.69 | 114.2 s | 190.5 s |
| **Optimized (`max_spans=4`, `window=2`, 420-char ctx)** | **0.87 (+0.06)** | **0.81 (+0.12)** | **26.1 s (4.4x faster)** | **41.0 s (4.6x faster)** |

**Optimized Per-Stage Latency Breakdown (CPU):**
- Hybrid Retrieval: `65.4 ms` p50 / `94.8 ms` p95
- Cross-Encoder Reranking: `737.9 ms` p50 / `1,297.9 ms` p95
- Extractive Synthesis: `0.4 ms` p50 / `0.7 ms` p95
- NLI Claim Verification: `26,137.1 ms` p50 / `41,012.1 ms` p95

---

## Quickstart (Local)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.ingestion.pipeline
python -m evals.run_retrieval_eval
python -m evals.run_verification_eval
python -m evals.run_e2e_eval
python -m pytest tests -v
ruff check src evals tests

uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

## Quickstart (Docker Compose)

```powershell
docker compose up --build
```

## Optional Live LLM Synthesis

By default, the service runs completely offline using extractive synthesis. Set these variables in `.env` to route synthesis through any OpenAI-compatible local server (such as LM Studio on port `1234` or Ollama on port `11434`) or cloud API, with automatic fallback to extractive mode on network errors:

```env
# LM Studio local server example:
LLM_BASE_URL=http://localhost:1234/v1
LLM_API_KEY=lm-studio
LLM_MODEL=<your-loaded-model-id>

# Or Ollama local server example:
# LLM_BASE_URL=http://localhost:11434/v1
# LLM_API_KEY=local
# LLM_MODEL=qwen2.5:7b
```
