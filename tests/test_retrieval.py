"""FAISS retrieval tests on a tiny synthetic set (no network, no LLM)."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from src.embeddings import EmbeddingService
from src.models import Chunk
from src.retrieval import DocumentIndex, search

from tests.conftest import TinyEmbedder


def _index() -> DocumentIndex:
    chunks = [
        Chunk(
            text="The principal loan amount is 425000 dollars for this purchase.",
            document="sample.pdf",
            page_start=18,
            page_end=18,
            chunk_id="chunk_31",
        ),
        Chunk(
            text="The property is a single family residence used as a primary home.",
            document="sample.pdf",
            page_start=4,
            page_end=4,
            chunk_id="chunk_4",
        ),
        Chunk(
            text="Hazard insurance and property taxes are escrowed monthly.",
            document="sample.pdf",
            page_start=9,
            page_end=9,
            chunk_id="chunk_9",
        ),
    ]
    embedder = EmbeddingService(model=TinyEmbedder(dim=32), dim=32)
    index = DocumentIndex(embedder=embedder)
    index.build(chunks)
    return index


def test_search_returns_expected_chunk() -> None:
    index = _index()
    results = search("What is the principal loan amount?", top_k=1, index=index)
    assert len(results) == 1
    hit = results[0]
    assert hit.chunk_id == "chunk_31"
    assert hit.page_start == 18
    assert hit.document == "sample.pdf"
    assert "425000" in hit.text
    assert hit.score is not None


def test_top_k_and_persist(tmp_path: Path) -> None:
    index = _index()
    results = index.search("escrowed taxes insurance", top_k=2)
    assert len(results) == 2
    assert results[0].chunk_id == "chunk_9"

    persist = tmp_path / "idx"
    index.save(persist)
    loaded = DocumentIndex(embedder=EmbeddingService(model=TinyEmbedder(dim=32), dim=32))
    loaded.load(persist)
    again = loaded.search("principal loan amount 425000", top_k=1)
    assert again[0].chunk_id == "chunk_31"
    assert again[0].page_start == 18


def test_pipeline_native_pdf_roundtrip(tmp_path: Path, monkeypatch) -> None:
    from src.pipeline import process_document

    processed_dir = tmp_path / "processed"
    index_root = tmp_path / "indexes"
    monkeypatch.setattr("src.pipeline.PROCESSED_DIR", processed_dir)
    monkeypatch.setattr("src.pipeline.INDEX_DIR", index_root)
    monkeypatch.setattr("src.pipeline.ensure_output_dirs", lambda: None)

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(
        fitz.Rect(36, 36, 576, 756),
        "Principal loan amount is 425000 dollars. Lender Summit National Mortgage. "
        "This conventional purchase loan is documented in the sample closing package.",
        fontsize=12,
    )
    pdf = tmp_path / "loan.pdf"
    doc.save(pdf)
    doc.close()

    artifacts = process_document(
        pdf, embedder=EmbeddingService(model=TinyEmbedder(dim=32), dim=32)
    )
    assert artifacts["processed"].exists()
    loaded = DocumentIndex(embedder=EmbeddingService(model=TinyEmbedder(dim=32), dim=32))
    loaded.load(artifacts["index_dir"])
    hit = loaded.search("principal loan amount 425000", top_k=1)[0]
    assert "425000" in hit.text
    assert hit.document == "loan.pdf"
