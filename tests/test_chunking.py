"""Chunking and metadata preservation tests."""

from __future__ import annotations

from src.chunking import chunk_pages
from src.models import PageContent


def test_chunks_preserve_document_and_pages() -> None:
    pages = [
        PageContent(page=2, method="native", text="Borrower Jordan Avery purchased the home. " * 8),
        PageContent(page=3, method="native", text="The principal loan amount is 425000 dollars. " * 8),
    ]
    chunks = chunk_pages(pages, "sample.pdf", chunk_size=120, overlap=20)
    assert chunks
    assert chunks[0].chunk_id == "chunk_0"
    assert all(chunk.document == "sample.pdf" for chunk in chunks)
    assert all(chunk.page_start >= 2 for chunk in chunks)
    assert any(chunk.page_end >= 3 for chunk in chunks)
    for chunk in chunks:
        payload = chunk.to_dict()
        assert set(payload) == {"text", "document", "page_start", "page_end", "chunk_id"}
        assert payload["text"]


def test_overlap_reuses_characters() -> None:
    text = " ".join(f"word{i:02d}" for i in range(40))
    pages = [PageContent(page=1, method="native", text=text)]
    chunks = chunk_pages(pages, "doc.pdf", chunk_size=80, overlap=20)
    assert len(chunks) >= 2
    # The start of chunk 1 should appear near the end of chunk 0.
    tail = chunks[0].text[-20:]
    assert any(token in chunks[1].text for token in tail.split() if token)


def test_empty_pages_are_skipped() -> None:
    pages = [
        PageContent(page=1, method="native", text="   "),
        PageContent(page=2, method="native", text="Enough content to keep this page in the index."),
    ]
    chunks = chunk_pages(pages, "doc.pdf", chunk_size=80, overlap=10)
    assert chunks
    assert all(chunk.page_start == 2 for chunk in chunks)


def test_invalid_overlap_raises() -> None:
    pages = [PageContent(page=1, method="native", text="abc")]
    try:
        chunk_pages(pages, "doc.pdf", chunk_size=10, overlap=10)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for overlap >= chunk_size")
