
"""Interactive CLI for querying the Hybrid RAG system with citations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generator import generate_rag_answer
from src.ingest import Document, chunk_documents, clean_markdown, load_documents
from src.retriever import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the FastAPI Hybrid RAG system")
    parser.add_argument("query", nargs="?", help="Question to ask (interactive if omitted)")
    parser.add_argument("--file", type=Path, help="Optional path to a single .md or .txt file to query")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--rerank", action="store_true", help="Enable Cross-Encoder reranking")
    args = parser.parse_args()

    if args.file:
        raw = args.file.read_text(encoding="utf-8")
        docs = [Document(doc_id=args.file.stem, title=args.file.name, text=clean_markdown(raw))]
    else:
        docs = load_documents()

    chunks = chunk_documents(docs, strategy="fixed")
    retriever = HybridRetriever(chunks)

    def _answer(q: str) -> None:
        hits = retriever.retrieve(q, mode=args.mode, top_k=5, rerank=args.rerank)
        print("\n--- Top Retrieved Sources ---")
        for h in hits:
            print(f"  [{h.rank}] {h.chunk.doc_id} (score={h.score:.4f})")
        print("\n--- Answer ---")
        print(generate_rag_answer(q, hits))
        print()

    if args.query:
        _answer(args.query)
        return

    print("FastAPI Hybrid RAG CLI (type 'exit' to quit)")
    while True:
        q = input("Question> ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        _answer(q)


if __name__ == "__main__":
    main()

