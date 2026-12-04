"""Unit tests for RRF fusion and BM25 retrieval."""

from src.ingest import Chunk
from src.retriever import HybridRetriever, rrf_fuse


def test_rrf_fuse_orders_consensus_items_highest():
    # Doc 2 is rank 1 in list A and rank 2 in list B -> highest consensus
    fused = rrf_fuse([[2, 0, 1], [3, 2, 0]], k=60)
    assert fused[0][0] == 2
    assert fused[0][1] > fused[1][1]


def test_bm25_retrieves_exact_identifier_and_dedups_parent():
    chunks = [
        Chunk("c1", "d1", "Errors", "Use HTTPException to return client errors.", "PARENT_ERR"),
        Chunk("c2", "d1", "Errors", "Pass status_code=404 to HTTPException.", "PARENT_ERR"),
        Chunk("c3", "d2", "CORS", "Configure CORSMiddleware with allow_origins.", "PARENT_CORS"),
    ]
    retriever = HybridRetriever(chunks)
    res = retriever.retrieve("HTTPException status_code", mode="bm25", top_k=2)
    assert len(res) == 2
    assert res[0].chunk.doc_id == "d1"
    # c1 and c2 share PARENT_ERR, so second result must be d2 (deduped!)
    assert res[1].chunk.doc_id == "d2"

