"""Build a 60-question FastAPI RAG evaluation benchmark across 4 question types."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.generator import call_llm
from src.ingest import load_documents


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    question: str
    expected_doc_id: str | None  # None for unanswerable questions
    reference_answer: str
    category: str  # factual | code_identifier | conceptual | unanswerable


UNANSWERABLE_QUESTIONS = [
    EvalQuestion(
        qid="unans_1",
        question="How do I configure FastAPI's built-in GraphQL Federation router?",
        expected_doc_id=None,
        reference_answer="I cannot answer this from the provided documentation.",
        category="unanswerable",
    ),
    EvalQuestion(
        qid="unans_2",
        question="What CLI flag enables FastAPI's automatic Kubernetes HorizontalPodAutoscaler generator?",
        expected_doc_id=None,
        reference_answer="I cannot answer this from the provided documentation.",
        category="unanswerable",
    ),
    EvalQuestion(
        qid="unans_3",
        question="How does FastAPI's native Redis Cluster cache backend serialize Pydantic models?",
        expected_doc_id=None,
        reference_answer="I cannot answer this from the provided documentation.",
        category="unanswerable",
    ),
    EvalQuestion(
        qid="unans_4",
        question="Which FastAPI decorator registers a gRPC protobuf service handler?",
        expected_doc_id=None,
        reference_answer="I cannot answer this from the provided documentation.",
        category="unanswerable",
    ),
    EvalQuestion(
        qid="unans_5",
        question="How do I enable FastAPI's built-in Stripe webhook signature middleware?",
        expected_doc_id=None,
        reference_answer="I cannot answer this from the provided documentation.",
        category="unanswerable",
    ),
]


def build_eval_dataset(output_path: str | Path = "data/eval_set.jsonl") -> list[EvalQuestion]:
    """Generate 55 grounded questions from the 28 FastAPI docs + 5 unanswerable = 60 total."""
    docs = load_documents()
    questions: list[EvalQuestion] = []

    # Generate 2 distinct questions per doc (28 * 2 = 56, take first 55)
    for idx, doc in enumerate(docs):
        if len(questions) >= 55:
            break
        prompt = (
            f"Document ID: {doc.doc_id}\n"
            f"Document Text:\n{doc.text[:1800]}\n\n"
            "Generate exactly 2 evaluation questions answerable ONLY from this document:\n"
            "1. category='code_identifier': asks about a specific class, parameter, decorator, or status code.\n"
            "2. category='conceptual': asks how or why a feature works in natural language without naming the exact class.\n"
            "Return ONLY a JSON array of 2 objects with keys: question, reference_answer, category."
        )
        raw = call_llm(prompt, temperature=0.2)
        print(f"  [{idx+1}/{len(docs)}] Generated questions for {doc.doc_id}", flush=True)
        start = raw.find("[")
        end = raw.rfind("]")
        items = json.loads(raw[start : end + 1])
        for j, item in enumerate(items[:2]):
            if len(questions) >= 55:
                break
            questions.append(
                EvalQuestion(
                    qid=f"q_{idx:02d}_{j}",
                    question=item["question"].strip(),
                    expected_doc_id=doc.doc_id,
                    reference_answer=item["reference_answer"].strip(),
                    category=item.get("category", "factual"),
                )
            )

    questions.extend(UNANSWERABLE_QUESTIONS)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q)) + "\n")
    return questions


if __name__ == "__main__":
    qs = build_eval_dataset()
    print(f"Saved {len(qs)} evaluation questions to data/eval_set.jsonl")

