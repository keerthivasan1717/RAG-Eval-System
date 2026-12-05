"""Hybrid retrieval: BM25 + Dense (FAISS) + Reciprocal Rank Fusion + Cross-Encoder Reranker."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Literal, Sequence

import faiss
import httpx
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.ingest import Chunk

load_dotenv()

RetrievalMode = Literal["dense", "bm25", "hybrid"]
RerankBackend = Literal["local", "nvidia"]

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize_code_aware(text: str) -> list[str]:
    """Tokenize preserving snake_case and CamelCase identifiers for BM25."""
    return TOKEN_RE.findall(text.lower())


def rrf_fuse(
    ranked_lists: Sequence[Sequence[int]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """Combine multiple ranked index lists using Reciprocal Rank Fusion (RRF).

    RRF(d) = sum_r 1 / (k + rank_r(d)), where rank is 1-based.
    """
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank_idx, doc_idx in enumerate(ranked, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank_idx)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int


class HybridRetriever:
    """Unified retriever supporting dense, bm25, hybrid (RRF), and cross-encoder reranking."""

    def __init__(
        self,
        chunks: list[Chunk],
        embed_model_name: str = "BAAI/bge-small-en-v1.5",
        rerank_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rrf_k: int = 60,
        embed_model: SentenceTransformer | None = None,
        reranker: CrossEncoder | None = None,
    ) -> None:
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.embed_model_name = embed_model_name
        self.rerank_model_name = rerank_model_name

        # 1. BM25 index (fast, zero network)
        tokenized = [tokenize_code_aware(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

        # 2. Dense FAISS index (lazy-loaded or injected)
        self._embed_model = embed_model
        self._reranker = reranker
        self._faiss_index: faiss.IndexFlatIP | None = None

    def _ensure_dense_index(self) -> None:
        if self._faiss_index is not None:
            return
        if self._embed_model is None:
            self._embed_model = SentenceTransformer(self.embed_model_name)
        texts = [c.text for c in self.chunks]
        embs = self._embed_model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embs_f32 = np.asarray(embs, dtype=np.float32)
        index = faiss.IndexFlatIP(embs_f32.shape[1])
        index.add(embs_f32)
        self._faiss_index = index

    def _ensure_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(self.rerank_model_name)
        return self._reranker

    def _search_bm25(self, query: str, top_k: int) -> list[tuple[int, float]]:
        q_tokens = tokenize_code_aware(query)
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def _search_dense(self, query: str, top_k: int) -> list[tuple[int, float]]:
        self._ensure_dense_index()
        assert self._embed_model is not None and self._faiss_index is not None
        q_emb = self._embed_model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores, indices = self._faiss_index.search(np.asarray(q_emb, dtype=np.float32), top_k)
        return [
            (int(idx), float(sc))
            for idx, sc in zip(indices[0], scores[0])
            if idx >= 0
        ]

    def _rerank_nvidia(self, query: str, candidates: list[tuple[int, float]]) -> list[tuple[int, float]]:
        api_key = os.getenv("NVIDIA_RERANK_API_KEY") or os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise RuntimeError("NVIDIA_RERANK_API_KEY (or NVIDIA_API_KEY) not set in .env")
        url = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"
        passages = [{"text": self.chunks[idx].text} for idx, _ in candidates]
        for attempt in range(4):
            try:
                with httpx.Client(timeout=20.0) as client:
                    resp = client.post(
                        url,
                        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                        json={
                            "model": "nvidia/nemotron-3.5-rerank-1b",
                            "query": {"text": query},
                            "passages": passages,
                            "truncate": "END",
                        },
                    )
                    if resp.status_code == 200:
                        rankings = resp.json()["rankings"]
                        return [
                            (candidates[r["index"]][0], float(r["logit"]))
                            for r in sorted(rankings, key=lambda x: x["logit"], reverse=True)
                        ]
                    if resp.status_code == 422:
                        return candidates  # Fall back to Stage-1 RRF if cloud safety filter rejects a doc chunk
                    if resp.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    resp.raise_for_status()
            except httpx.HTTPError:
                time.sleep(1.5)
        raise RuntimeError("NVIDIA rerank API failed after retries")

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        rerank: bool = False,
        candidate_k: int = 20,
        rerank_backend: RerankBackend = "local",
    ) -> list[RetrievedChunk]:
        """Retrieve top_k chunks, optionally reranking top `candidate_k` with Cross-Encoder or NVIDIA NIM."""
        fetch_k = max(top_k, candidate_k) if rerank else max(top_k * 2, top_k)

        if mode == "bm25":
            candidates = self._search_bm25(query, fetch_k)
        elif mode == "dense":
            candidates = self._search_dense(query, fetch_k)
        elif mode == "hybrid":
            bm25_ranked = [idx for idx, _ in self._search_bm25(query, fetch_k)]
            dense_ranked = [idx for idx, _ in self._search_dense(query, fetch_k)]
            candidates = rrf_fuse([bm25_ranked, dense_ranked], k=self.rrf_k)[:fetch_k]
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        if rerank and candidates:
            if rerank_backend == "nvidia":
                candidates = self._rerank_nvidia(query, candidates)
            else:
                reranker = self._ensure_reranker()
                pairs = [(query, self.chunks[idx].text) for idx, _ in candidates]
                rerank_scores = reranker.predict(pairs)
                candidates = sorted(
                    [(idx, float(sc)) for (idx, _), sc in zip(candidates, rerank_scores)],
                    key=lambda x: x[1],
                    reverse=True,
                )

        # Deduplicate by context_text (crucial for parent_child so we don't repeat parents)
        results: list[RetrievedChunk] = []
        seen_ctx: set[str] = set()
        for idx, sc in candidates:
            ch = self.chunks[idx]
            if ch.context_text in seen_ctx:
                continue
            seen_ctx.add(ch.context_text)
            results.append(RetrievedChunk(chunk=ch, score=sc, rank=len(results) + 1))
            if len(results) >= top_k:
                break

        return results

