"""Unit tests for Recall@k, MRR@k, and NDCG@k calculations."""

import math

from src.eval.run_eval import compute_retrieval_metrics


def test_retrieval_metrics_rank_2():
    recall, mrr, ndcg = compute_retrieval_metrics(["doc_a", "doc_b", "doc_c"], "doc_b", k=5)
    assert recall == 1.0
    assert mrr == 0.5
    assert abs(ndcg - (1.0 / math.log2(3))) < 1e-6


def test_retrieval_metrics_miss():
    assert compute_retrieval_metrics(["doc_a", "doc_c"], "doc_b", k=5) == (0.0, 0.0, 0.0)

