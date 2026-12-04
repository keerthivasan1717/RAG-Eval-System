# Hybrid RAG System with Systematic Evaluation

A production-style Retrieval-Augmented Generation (RAG) system over **28 official FastAPI Markdown docs**, evaluated on a **60-question benchmark** (`55` grounded across `code_identifier` and `conceptual` categories + `5` unanswerable hallucination checks).

## Architecture

1. **Chunking Strategies (`src/ingest.py`)**:
   - `fixed`: 250-word sliding window with 40-word overlap
   - `markdown`: Header-aware (`#`/`##`/`###`) splitter
   - `parent_child`: 110-word child chunks for retrieval, 400-word parent context for generation
2. **Hybrid Retrieval & Reranking (`src/retriever.py`)**:
   - **BM25** (`rank-bm25` with code-aware identifier tokenization)
   - **Dense** (`BAAI/bge-small-en-v1.5` + `FAISS IndexFlatIP`)
   - **Hybrid Fusion**: Reciprocal Rank Fusion ($\text{RRF}, k=60$)
   - **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` with parent-context deduplication
3. **Evaluation (`src/eval/run_eval.py`)**:
   - Retrieval: `Recall@5`, `MRR@5`, `NDCG@5`, `p95 Latency (ms)`
   - Generation: LLM-as-a-judge `Faithfulness` & `Answer Correctness`

## Ablation Results

See [`results/ablation_report.md`](results/ablation_report.md):

| Chunking | Retriever | Rerank | Recall@5 | MRR@5 | NDCG@5 | p95 Latency (ms) | Faithfulness | Correctness |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | hybrid | No | 1.000 | 0.935 | 0.951 | 26.3 | - | - |
| markdown | hybrid | No | 1.000 | 0.917 | 0.938 | 22.1 | - | - |
| parent_child | hybrid | No | 1.000 | 0.891 | 0.918 | 30.2 | - | - |
| fixed | bm25 | No | 0.964 | 0.885 | 0.905 | 1.6 | - | - |
| fixed | dense | No | 0.964 | 0.892 | 0.911 | 25.8 | - | - |
| **fixed** | **hybrid** | **No** | **1.000** | **0.935** | **0.951** | **20.7** | **1.000** | **1.000** |
| fixed | hybrid | Yes | 1.000 | 0.947 | 0.960 | 2202.3 | 0.993 | 1.000 |

## Quick Start

```bash
uv sync
.venv/bin/python -m pytest -v
.venv/bin/python -m src.app "How do I run code on app startup and shutdown?"
```
