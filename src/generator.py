"""Grounded RAG answer generator and LLM-as-a-judge using Gemini (with Groq fallback)."""

from __future__ import annotations

import json
import os
import time
from typing import Sequence

import httpx
from dotenv import load_dotenv

from src.retriever import RetrievedChunk

load_dotenv()


def call_llm(prompt: str, system: str = "", temperature: float = 0.0) -> str:
    """Call Groq (`openai/gpt-oss-20b`), NVIDIA NIM (`nemotron-3-ultra`), or Gemini."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    nvidia_key = os.getenv("NVIDIA_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if nvidia_key:
        url = "https://integrate.api.nvidia.com/v1/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        for attempt in range(3):
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(
                        url,
                        headers={"Authorization": f"Bearer {nvidia_key}"},
                        json={
                            "model": "nvidia/nemotron-3-ultra-550b-a55b",
                            "messages": messages,
                            "temperature": temperature,
                            "max_tokens": 1024,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    if resp.status_code == 200:
                        return resp.json()["choices"][0]["message"]["content"].strip()
                    if resp.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
            except Exception:
                time.sleep(1.5)

    if groq_key:
        url = "https://api.groq.com/openai/v1/chat/completions"
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        for attempt in range(5):
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(
                        url,
                        headers={"Authorization": f"Bearer {groq_key}"},
                        json={
                            "model": "openai/gpt-oss-20b",
                            "messages": messages,
                            "temperature": temperature,
                        },
                    )
                    if resp.status_code == 200:
                        return resp.json()["choices"][0]["message"]["content"].strip()
                    if resp.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
            except Exception:
                time.sleep(1.5)

    if gemini_key:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={gemini_key}"
        )
        full_prompt = f"{system}\n\n{prompt}".strip() if system else prompt
        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    raise RuntimeError("No working GROQ_API_KEY or GEMINI_API_KEY found in .env")


def generate_rag_answer(query: str, retrieved: Sequence[RetrievedChunk]) -> str:
    """Generate an answer strictly grounded in retrieved chunks with [doc_id] citations."""
    context_blocks = []
    for item in retrieved:
        context_blocks.append(
            f"[Source: {item.chunk.doc_id} | Section: {item.chunk.section}]\n"
            f"{item.chunk.context_text}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)

    system = (
        "You are a precise technical documentation assistant. "
        "Answer ONLY using the provided context. Cite sources as [doc_id]. "
        "If the context does not contain the answer, respond exactly: "
        "'I cannot answer this from the provided documentation.'"
    )
    prompt = f"Context:\n{context_str}\n\nQuestion: {query}\nAnswer:"
    return call_llm(prompt, system=system, temperature=0.0)


def judge_answer(
    query: str,
    reference_answer: str,
    generated_answer: str,
    context_text: str,
) -> dict[str, float]:
    """LLM-as-a-judge scoring Faithfulness (0-1) and Answer Correctness (0-1)."""
    prompt = (
        "Score the generated answer on two metrics from 0.0 to 1.0:\n"
        "1. faithfulness: 1.0 if every claim is supported by the Context (or it properly refuses an unanswerable question), 0.0 if it hallucinates.\n"
        "2. correctness: 1.0 if it matches the Reference Answer's key facts, 0.0 if wrong.\n"
        "Return ONLY valid JSON: {\"faithfulness\": float, \"correctness\": float}\n\n"
        f"Question: {query}\n"
        f"Reference Answer: {reference_answer}\n"
        f"Context: {context_text[:2500]}\n"
        f"Generated Answer: {generated_answer}\n"
    )
    raw = call_llm(prompt, temperature=0.0)
    # Extract JSON even if wrapped in markdown fences
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1:
        parsed = json.loads(raw[start : end + 1])
        return {
            "faithfulness": float(parsed.get("faithfulness", 0.0)),
            "correctness": float(parsed.get("correctness", 0.0)),
        }
    return {"faithfulness": 0.0, "correctness": 0.0}

