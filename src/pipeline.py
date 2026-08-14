"""End-to-end orchestration: parse → chunk → embed → persist."""

from __future__ import annotations

import logging
from pathlib import Path

from src.chunking import chunk_document
from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    INDEX_DIR,
    PROCESSED_DIR,
    ensure_output_dirs,
)
from src.embeddings import EmbeddingService
from src.models import ProcessedDocument
from src.pdf_parser import parse_pdf
from src.retrieval import DocumentIndex
from src.utils import save_json

logger = logging.getLogger(__name__)


def index_dir_for(pdf_path: str | Path) -> Path:
    return INDEX_DIR / Path(pdf_path).stem


def processed_path_for(pdf_path: str | Path) -> Path:
    return PROCESSED_DIR / f"{Path(pdf_path).stem}.json"


def process_document(
    pdf_path: str | Path,
    *,
    ocr_engine: str = "paddleocr",
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    embedder: EmbeddingService | None = None,
) -> dict[str, Path]:
    """
    Run the full local pipeline on one PDF and persist artifacts.

    Returns paths to the processed JSON and the FAISS index directory.
    """
    ensure_output_dirs()
    path = Path(pdf_path)
    processed: ProcessedDocument = parse_pdf(path, ocr_engine=ocr_engine)

    processed_path = processed_path_for(path)
    save_json(processed_path, processed.to_dict())
    logger.info("Wrote processed pages to %s", processed_path)

    chunks = chunk_document(processed, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise RuntimeError(
            f"No text chunks were produced from {path.name}. "
            "The PDF may be empty, or OCR may be unavailable for scanned pages."
        )

    persist_dir = index_dir_for(path)
    save_json(persist_dir / "chunks.json", [chunk.to_dict() for chunk in chunks])

    index = DocumentIndex(embedder=embedder)
    index.build(chunks)
    index.save(persist_dir)

    return {
        "processed": processed_path,
        "index_dir": persist_dir,
    }
