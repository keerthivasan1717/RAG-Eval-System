"""Unit tests for document chunking strategies."""

from src.ingest import Document, chunk_documents


def test_three_chunking_strategies():
    long_body = " ".join(f"word{i}" for i in range(450))
    doc = Document(
        doc_id="sample_doc",
        title="Sample Guide",
        text=f"# Sample Guide\nIntro text.\n\n## Section A\n{long_body}\n\n## Section B\nShort section.",
    )

    fixed = chunk_documents([doc], strategy="fixed", chunk_words=200, overlap_words=30)
    md = chunk_documents([doc], strategy="markdown", chunk_words=200, overlap_words=30)
    pc = chunk_documents([doc], strategy="parent_child", child_words=100)

    assert len(fixed) >= 2
    assert all(c.doc_id == "sample_doc" for c in fixed)

    assert any("Section A" in c.section for c in md)
    assert any("Section B" in c.section for c in md)

    # Parent context should be at least as long as the indexed child text
    assert len(pc) > len(md)
    assert all(len(c.context_text) >= len(c.text) - 5 for c in pc)

