# Changelog

## v0.1.0
- Curated 28 FastAPI Markdown docs + `fixed`, `markdown`, and `parent_child` chunkers
- Hybrid retrieval (`BM25Okapi` + `FAISS` `bge-small-en-v1.5` + RRF) with local & NVIDIA reranker options
- 60-question evaluation benchmark (`Recall@5`, `MRR@5`, `NDCG@5`, `Faithfulness`, `Correctness`)
- Interactive CLI (`src/app.py`) with `--file`, `--mode`, and `--rerank` flags
