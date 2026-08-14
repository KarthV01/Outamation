"""Project-wide paths and tunable defaults."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
EVAL_DIR = DATA_DIR / "eval"
PROCESSED_DIR = OUTPUT_DIR / "processed"
INDEX_DIR = OUTPUT_DIR / "indexes"
BENCHMARK_DIR = OUTPUT_DIR / "benchmarks"

# Native-text routing: pages below these thresholds are sent to OCR.
NATIVE_TEXT_MIN_CHARS = 80
NATIVE_TEXT_MIN_ALNUM_RATIO = 0.30

# Rendering / OCR
OCR_DPI = 200
OCR_MIN_WIDTH = 1200
DEFAULT_OCR_ENGINE = "paddleocr"  # paddleocr | tesseract | auto

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Embeddings / retrieval
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DIM = 384  # all-MiniLM-L6-v2
DEFAULT_TOP_K = 5

# Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")


def ensure_output_dirs() -> None:
    """Create output folders used by the pipeline."""
    for path in (OUTPUT_DIR, PROCESSED_DIR, INDEX_DIR, BENCHMARK_DIR):
        path.mkdir(parents=True, exist_ok=True)
