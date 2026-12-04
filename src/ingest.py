"""Document loading and 3 chunking strategies (fixed, markdown, parent-child)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ChunkStrategy = Literal["fixed", "markdown", "parent_child"]

INCLUDE_DIRECTIVE_RE = re.compile(r"\{\*.*?\*\}", re.DOTALL)
HEADER_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section: str
    text: str          # Indexed/embedded text
    context_text: str  # Text passed to generator (equals `text` unless parent_child)


def clean_markdown(raw: str) -> str:
    """Remove MkDocs include directives and collapse excessive blank lines."""
    cleaned = INCLUDE_DIRECTIVE_RE.sub("", raw)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_documents(raw_dir: str | Path = "data/raw") -> list[Document]:
    docs: list[Document] = []
    for path in sorted(Path(raw_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        cleaned = clean_markdown(raw)
        first_line = cleaned.splitlines()[0] if cleaned else path.stem
        title = first_line.lstrip("# ").strip()
        docs.append(Document(doc_id=path.stem, title=title, text=cleaned))
    return docs


def _split_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [" ".join(words)]
    step = max(1, size - overlap)
    slices: list[str] = []
    for start in range(0, len(words), step):
        part = words[start : start + size]
        slices.append(" ".join(part))
        if start + size >= len(words):
            break
    return slices


def _split_markdown_sections(doc: Document) -> list[tuple[str, str]]:
    """Split a Markdown document into (section_header, section_body) pairs."""
    matches = list(HEADER_RE.finditer(doc.text))
    if not matches:
        return [(doc.title, doc.text)]

    sections: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        header = m.group(2).strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(doc.text)
        body = doc.text[start:end].strip()
        if body:
            sections.append((header, body))
    return sections


def chunk_documents(
    docs: list[Document],
    strategy: ChunkStrategy = "markdown",
    chunk_words: int = 250,
    overlap_words: int = 40,
    child_words: int = 110,
) -> list[Chunk]:
    """Chunk documents using `fixed`, `markdown`, or `parent_child` strategy."""
    chunks: list[Chunk] = []

    for doc in docs:
        if strategy == "fixed":
            for idx, part in enumerate(_split_words(doc.text, chunk_words, overlap_words)):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}::fixed::{idx}",
                        doc_id=doc.doc_id,
                        section=doc.title,
                        text=part,
                        context_text=part,
                    )
                )

        elif strategy == "markdown":
            idx = 0
            for sec_name, sec_body in _split_markdown_sections(doc):
                for part in _split_words(sec_body, chunk_words, overlap_words):
                    tagged = f"[{doc.title} > {sec_name}]\n{part}"
                    chunks.append(
                        Chunk(
                            chunk_id=f"{doc.doc_id}::md::{idx}",
                            doc_id=doc.doc_id,
                            section=sec_name,
                            text=tagged,
                            context_text=tagged,
                        )
                    )
                    idx += 1

        elif strategy == "parent_child":
            idx = 0
            for sec_name, sec_body in _split_markdown_sections(doc):
                for parent in _split_words(sec_body, size=400, overlap=50):
                    parent_ctx = f"[{doc.title} > {sec_name}]\n{parent}"
                    for child in _split_words(parent, size=child_words, overlap=20):
                        chunks.append(
                            Chunk(
                                chunk_id=f"{doc.doc_id}::pc::{idx}",
                                doc_id=doc.doc_id,
                                section=sec_name,
                                text=f"[{doc.title} > {sec_name}]\n{child}",
                                context_text=parent_ctx,
                            )
                        )
                        idx += 1
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")

    return chunks

