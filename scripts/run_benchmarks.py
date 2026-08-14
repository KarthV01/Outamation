#!/usr/bin/env python
"""Run OCR comparison, retrieval evaluation, and optional answer evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import BENCHMARK_DIR, EVAL_DIR, INDEX_DIR, ensure_output_dirs
from src.evaluation import benchmark_ocr_engines, evaluate_answers, evaluate_retrieval
from src.llm import GeminiConfigError
from src.rag import answer_question
from src.retrieval import DocumentIndex
from src.utils import latest_index_dir, load_json, save_json, setup_logging


def _resolve_image_path(raw: str) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    candidate = ROOT / path
    if candidate.exists():
        return candidate
    return path


def load_ocr_samples(path: Path) -> list[dict]:
    samples = load_json(path)
    resolved = []
    for sample in samples:
        item = dict(sample)
        item["image"] = str(_resolve_image_path(sample["image"]))
        resolved.append(item)
    return resolved


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Benchmark OCR engines and evaluate retrieval / answers."
    )
    parser.add_argument(
        "--ocr-samples",
        type=Path,
        default=EVAL_DIR / "ocr_ground_truth.json",
        help="JSON list of {image, ground_truth, source_page}",
    )
    parser.add_argument(
        "--qa-file",
        type=Path,
        default=EVAL_DIR / "qa_eval.json",
        help="JSON list of {question, expected_answer, expected_page}",
    )
    parser.add_argument("--index-dir", help="Processed FAISS index directory")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--skip-retrieval", action="store_true")
    parser.add_argument("--skip-answers", action="store_true")
    args = parser.parse_args()

    ensure_output_dirs()
    summary: dict = {}

    if not args.skip_ocr:
        ocr_path = args.ocr_samples if args.ocr_samples.is_absolute() else ROOT / args.ocr_samples
        if not ocr_path.exists():
            print(
                f"OCR sample file not found: {ocr_path}\n"
                "Run: python scripts/create_sample_pdf.py",
                file=sys.stderr,
            )
        else:
            samples = load_ocr_samples(ocr_path)
            ocr_rows = benchmark_ocr_engines(samples)
            ocr_json = BENCHMARK_DIR / "ocr_benchmark.json"
            ocr_csv = BENCHMARK_DIR / "ocr_benchmark.csv"
            save_json(ocr_json, ocr_rows)
            pd.DataFrame(ocr_rows).to_csv(ocr_csv, index=False)
            summary["ocr_benchmark"] = {
                "n_rows": len(ocr_rows),
                "json": str(ocr_json),
                "csv": str(ocr_csv),
            }
            print(f"OCR benchmark -> {ocr_csv}")

    index = None
    index_dir = None
    if not args.skip_retrieval or not args.skip_answers:
        if args.index_dir:
            index_dir = Path(args.index_dir)
            index_dir = index_dir if index_dir.is_absolute() else ROOT / index_dir
        else:
            index_dir = latest_index_dir(INDEX_DIR)
        if index_dir is None:
            print(
                "No FAISS index found. Skipping retrieval/answer evaluation.\n"
                "Run: python scripts/process_document.py data/input/sample_mortgage.pdf",
                file=sys.stderr,
            )
            args.skip_retrieval = True
            args.skip_answers = True
        else:
            index = DocumentIndex()
            index.load(index_dir)

    qa_path = args.qa_file if args.qa_file.is_absolute() else ROOT / args.qa_file
    cases = load_json(qa_path) if qa_path.exists() else []

    if not args.skip_retrieval:
        if not cases:
            print(f"No QA cases found at {qa_path}", file=sys.stderr)
        else:
            retrieval = evaluate_retrieval(index, cases)
            dest = BENCHMARK_DIR / "retrieval_eval.json"
            save_json(dest, retrieval)
            summary["retrieval"] = {
                "n": retrieval["n"],
                "hit_rate": retrieval["hit_rate"],
                "json": str(dest),
            }
            print(f"Retrieval evaluation -> {dest}")
            print(json.dumps(retrieval["hit_rate"], indent=2))

    if not args.skip_answers:
        if not cases:
            print(f"No QA cases found at {qa_path}", file=sys.stderr)
        else:
            try:
                predictions = [
                    answer_question(case["question"], index, top_k=5) for case in cases
                ]
                answers = evaluate_answers(predictions, cases)
                dest = BENCHMARK_DIR / "answer_eval.json"
                save_json(dest, answers)
                summary["answers"] = {
                    "n": answers["n"],
                    "exactish_match_rate": answers["exactish_match_rate"],
                    "json": str(dest),
                }
                print(f"Answer evaluation -> {dest}")
                print(f"normalized match rate: {answers['exactish_match_rate']}")
            except GeminiConfigError as exc:
                print(str(exc), file=sys.stderr)
                summary["answers"] = {"skipped": True, "reason": str(exc)}

    save_json(BENCHMARK_DIR / "summary.json", summary)
    print(f"Summary -> {BENCHMARK_DIR / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
