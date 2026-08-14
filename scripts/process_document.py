#!/usr/bin/env python
"""Parse a PDF, OCR scanned pages if needed, chunk, embed, and save a FAISS index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import process_document
from src.utils import setup_logging


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Process a mortgage PDF into text, chunks, and a FAISS index."
    )
    parser.add_argument("pdf", type=Path, help="Path to the input PDF")
    parser.add_argument(
        "--ocr-engine",
        default="paddleocr",
        choices=["paddleocr", "tesseract", "auto"],
        help="OCR engine for pages without usable native text (default: paddleocr)",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args()

    pdf_path = args.pdf if args.pdf.is_absolute() else ROOT / args.pdf
    if not pdf_path.exists():
        print(f"PDF not found: {pdf_path}", file=sys.stderr)
        return 1

    artifacts = process_document(
        pdf_path,
        ocr_engine=args.ocr_engine,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    print(f"Processed JSON: {artifacts['processed']}")
    print(f"FAISS index:    {artifacts['index_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
