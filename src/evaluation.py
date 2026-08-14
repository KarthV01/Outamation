"""OCR comparison, retrieval hit-rate, and simple answer matching."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.models import SearchResult
from src.ocr import (
    OCRDependencyError,
    ocr_with_paddle,
    ocr_with_tesseract,
    paddle_available,
    paddle_status_message,
    tesseract_available,
    tesseract_status_message,
)
from src.preprocessing import normalize_extracted_text
from src.retrieval import DocumentIndex

logger = logging.getLogger(__name__)


def levenshtein(a: str, b: str) -> int:
    """Classic edit distance (insert / delete / substitute)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            ins = curr[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            curr.append(min(ins, delete, sub))
        prev = curr
    return prev[-1]


def character_error_rate(hypothesis: str, reference: str) -> float | None:
    if not reference:
        return None
    return levenshtein(hypothesis, reference) / len(reference)


def normalize_answer(text: str) -> str:
    cleaned = (text or "").lower().strip()
    cleaned = cleaned.replace(",", "")
    cleaned = re.sub(r"[\$%]", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9.\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def answers_match(predicted: str, expected: str) -> bool:
    """Conservative normalized containment / numeric match. Not a model score."""
    pred = normalize_answer(predicted)
    exp = normalize_answer(expected)
    if not pred or not exp:
        return False
    if exp in pred or pred in exp:
        return True
    pred_nums = re.findall(r"\d+(?:\.\d+)?", pred)
    exp_nums = re.findall(r"\d+(?:\.\d+)?", exp)
    if exp_nums and pred_nums and exp_nums[0] == pred_nums[0]:
        return True
    return False


def _load_image(path: str | Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def benchmark_ocr_engines(
    samples: list[dict[str, Any]],
    *,
    engines: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Run Tesseract and/or PaddleOCR on the same sample images.

    This is an experiment, not part of the normal per-page pipeline.
    """
    wanted = engines or ["paddleocr", "tesseract"]
    rows: list[dict[str, Any]] = []

    for sample in samples:
        image_path = Path(sample["image"])
        ground_truth = normalize_extracted_text(sample.get("ground_truth") or "")
        if not image_path.exists():
            rows.append(
                {
                    "image": str(image_path),
                    "engine": None,
                    "error": f"Image not found: {image_path}",
                }
            )
            continue
        image = _load_image(image_path)

        for engine in wanted:
            row: dict[str, Any] = {
                "image": str(image_path),
                "engine": engine,
                "source_page": sample.get("source_page"),
                "available": False,
                "seconds": None,
                "text_length": None,
                "character_error_rate": None,
                "text": None,
                "error": None,
            }
            try:
                if engine == "paddleocr":
                    if not paddle_available():
                        row["error"] = paddle_status_message()
                        rows.append(row)
                        continue
                    start = time.perf_counter()
                    text, _ = ocr_with_paddle(image)
                    elapsed = time.perf_counter() - start
                elif engine == "tesseract":
                    if not tesseract_available():
                        row["error"] = tesseract_status_message()
                        rows.append(row)
                        continue
                    start = time.perf_counter()
                    text, _ = ocr_with_tesseract(image)
                    elapsed = time.perf_counter() - start
                else:
                    row["error"] = f"Unknown engine {engine}"
                    rows.append(row)
                    continue
            except OCRDependencyError as exc:
                row["error"] = str(exc)
                rows.append(row)
                continue
            except Exception as exc:
                row["error"] = str(exc)
                rows.append(row)
                continue

            text = normalize_extracted_text(text)
            row["available"] = True
            row["seconds"] = round(elapsed, 4)
            row["text_length"] = len(text)
            row["text"] = text
            if ground_truth:
                hyp = re.sub(r"\s+", " ", text).strip().lower()
                ref = re.sub(r"\s+", " ", ground_truth).strip().lower()
                row["character_error_rate"] = character_error_rate(hyp, ref)
                row["ground_truth_length"] = len(ref)
            rows.append(row)
    return rows


def _pages_in_results(results: list[SearchResult]) -> set[int]:
    pages: set[int] = set()
    for item in results:
        for page in range(item.page_start, item.page_end + 1):
            pages.add(page)
    return pages


def evaluate_retrieval(
    index: DocumentIndex,
    cases: list[dict[str, Any]],
    *,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """
    Hit rate: does the expected page appear in the top-k retrieved chunks?
    """
    max_k = max(ks)
    hits = {k: 0 for k in ks}
    rows: list[dict[str, Any]] = []

    for case in cases:
        question = case["question"]
        expected_page = int(case["expected_page"])
        results = index.search(question, top_k=max_k)
        row = {
            "question": question,
            "expected_page": expected_page,
            "retrieved_pages": sorted(_pages_in_results(results)),
        }
        for k in ks:
            found = expected_page in _pages_in_results(results[:k])
            row[f"hit_at_{k}"] = found
            if found:
                hits[k] += 1
        rows.append(row)

    n = len(cases) or 1
    return {
        "n": len(cases),
        "hit_rate": {f"hit@{k}": hits[k] / n if cases else None for k in ks},
        "cases": rows,
    }


def evaluate_answers(
    predictions: list[dict[str, Any]],
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare generated answers to expected strings with normalized matching."""
    by_question = {item["question"]: item for item in predictions}
    rows = []
    matches = 0
    for case in cases:
        question = case["question"]
        expected = case.get("expected_answer", "")
        predicted = (by_question.get(question) or {}).get("answer", "")
        ok = answers_match(predicted, expected)
        if ok:
            matches += 1
        rows.append(
            {
                "question": question,
                "expected_answer": expected,
                "predicted_answer": predicted,
                "match": ok,
            }
        )
    return {
        "n": len(cases),
        "exactish_match_rate": matches / len(cases) if cases else None,
        "cases": rows,
    }
