"""Retrieval & generation ablation runner over the 60-question eval benchmark."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.eval.build_dataset import EvalQuestion
from src.generator import generate_rag_answer, judge_answer
from src.ingest import ChunkStrategy, chunk_documents, load_documents
from src.retriever import HybridRetriever, RetrievalMode


@dataclass
class AblationRow:
    chunk_strategy: str
    retrieval_mode: str
    rerank: bool
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    p95_latency_ms: float
    faithfulness: float | None = None
    correctness: float | None = None


def compute_retrieval_metrics(
    retrieved_doc_ids: Sequence[str],
    expected_doc_id: str,
    k: int = 5,
) -> tuple[float, float, float]:
    """Compute (Recall@k, MRR@k, NDCG@k) for a single-relevant-doc query."""
    top = list(retrieved_doc_ids[:k])
    # Deduplicate doc_ids preserving first-seen rank for fair doc-level NDCG
    seen: list[str] = []
    for d in top:
        if d not in seen:
            seen.append(d)

    if expected_doc_id not in seen:
        return 0.0, 0.0, 0.0

    rank = seen.index(expected_doc_id) + 1  # 1-based
    recall = 1.0
    mrr = 1.0 / rank
    ndcg = 1.0 / math.log2(rank + 1)
    return recall, mrr, ndcg


def load_eval_set(path: str | Path = "data/eval_set.jsonl") -> list[EvalQuestion]:
    questions: list[EvalQuestion] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(EvalQuestion(**json.loads(line)))
    return questions


def evaluate_config(
    retriever: HybridRetriever,
    questions: list[EvalQuestion],
    chunk_strategy: str,
    mode: RetrievalMode,
    rerank: bool,
    run_generation: bool = False,
    gen_sample_n: int = 15,
) -> AblationRow:
    answerable = [q for q in questions if q.expected_doc_id is not None]
    recalls, mrrs, ndcgs, latencies_ms = [], [], [], []

    for q in answerable:
        t0 = time.perf_counter()
        hits = retriever.retrieve(q.question, mode=mode, top_k=5, rerank=rerank)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        doc_ids = [h.chunk.doc_id for h in hits]
        r, m, n = compute_retrieval_metrics(doc_ids, q.expected_doc_id or "", k=5)
        recalls.append(r)
        mrrs.append(m)
        ndcgs.append(n)

    faith_scores: list[float] = []
    corr_scores: list[float] = []
    if run_generation:
        # Stratified sample: first (gen_sample_n - 5) answerable + all 5 unanswerable
        unans = [q for q in questions if q.expected_doc_id is None]
        sample = answerable[: max(1, gen_sample_n - len(unans))] + unans
        for q in sample:
            hits = retriever.retrieve(q.question, mode=mode, top_k=5, rerank=rerank)
            ans = generate_rag_answer(q.question, hits)
            ctx = "\n\n".join(h.chunk.context_text for h in hits)
            scores = judge_answer(q.question, q.reference_answer, ans, ctx)
            faith_scores.append(scores["faithfulness"])
            corr_scores.append(scores["correctness"])

    return AblationRow(
        chunk_strategy=chunk_strategy,
        retrieval_mode=mode,
        rerank=rerank,
        recall_at_5=float(np.mean(recalls)),
        mrr_at_5=float(np.mean(mrrs)),
        ndcg_at_5=float(np.mean(ndcgs)),
        p95_latency_ms=float(np.percentile(latencies_ms, 95)),
        faithfulness=float(np.mean(faith_scores)) if faith_scores else None,
        correctness=float(np.mean(corr_scores)) if corr_scores else None,
    )


def run_ablation_suite(output_dir: str | Path = "results") -> list[AblationRow]:
    docs = load_documents()
    questions = load_eval_set()

    # Load shared models once so we don't reload weights 6 times!
    embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    rows: list[AblationRow] = []

    # 1. Chunking ablation (holding retrieval = hybrid, rerank = False)
    retrievers: dict[ChunkStrategy, HybridRetriever] = {}
    for strategy in ("fixed", "markdown", "parent_child"):
        chunks = chunk_documents(docs, strategy=strategy)  # type: ignore[arg-type]
        ret = HybridRetriever(chunks, embed_model=embed_model, reranker=reranker)
        retrievers[strategy] = ret  # type: ignore[index]
        rows.append(
            evaluate_config(ret, questions, strategy, mode="hybrid", rerank=False)
        )

    # Pick best chunker by MRR@5
    best_strategy = max(rows, key=lambda r: r.mrr_at_5).chunk_strategy
    best_ret = retrievers[best_strategy]  # type: ignore[index]

    # 2. Retriever + Reranker ablation (holding chunker = best_strategy)
    for mode in ("bm25", "dense"):
        rows.append(
            evaluate_config(best_ret, questions, best_strategy, mode=mode, rerank=False)  # type: ignore[arg-type]
        )

    # Hybrid + Rerank (with LLM-as-a-judge generation metrics on top-2 configs)
    rows.append(
        evaluate_config(
            best_ret,
            questions,
            best_strategy,
            mode="hybrid",
            rerank=False,
            run_generation=True,
        )
    )
    rows.append(
        evaluate_config(
            best_ret,
            questions,
            best_strategy,
            mode="hybrid",
            rerank=True,
            run_generation=True,
        )
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ablation_metrics.json").write_text(
        json.dumps([asdict(r) for r in rows], indent=2),
        encoding="utf-8",
    )
    (out / "ablation_report.md").write_text(
        format_ablation_markdown(rows),
        encoding="utf-8",
    )
    return rows


def format_ablation_markdown(rows: Sequence[AblationRow]) -> str:
    lines = [
        "# RAG Ablation Evaluation Results\n",
        "| Chunking | Retriever | Rerank | Recall@5 | MRR@5 | NDCG@5 | p95 Latency (ms) | Faithfulness | Correctness |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        faith = f"{r.faithfulness:.3f}" if r.faithfulness is not None else "-"
        corr = f"{r.correctness:.3f}" if r.correctness is not None else "-"
        lines.append(
            f"| {r.chunk_strategy} | {r.retrieval_mode} | {'Yes' if r.rerank else 'No'} | "
            f"{r.recall_at_5:.3f} | {r.mrr_at_5:.3f} | {r.ndcg_at_5:.3f} | "
            f"{r.p95_latency_ms:.1f} | {faith} | {corr} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    results = run_ablation_suite()
    print(format_ablation_markdown(results))

