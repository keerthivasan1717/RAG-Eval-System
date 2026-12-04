# RAG Ablation Evaluation Results

| Chunking | Retriever | Rerank | Recall@5 | MRR@5 | NDCG@5 | p95 Latency (ms) | Faithfulness | Correctness |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | hybrid | No | 1.000 | 0.935 | 0.951 | 26.3 | - | - |
| markdown | hybrid | No | 1.000 | 0.917 | 0.938 | 22.1 | - | - |
| parent_child | hybrid | No | 1.000 | 0.891 | 0.918 | 30.2 | - | - |
| fixed | bm25 | No | 0.964 | 0.885 | 0.905 | 1.6 | - | - |
| fixed | dense | No | 0.964 | 0.892 | 0.911 | 25.8 | - | - |
| fixed | hybrid | No | 1.000 | 0.935 | 0.951 | 20.7 | 1.000 | 1.000 |
| fixed | hybrid | Yes | 1.000 | 0.947 | 0.960 | 2202.3 | 0.993 | 1.000 |
