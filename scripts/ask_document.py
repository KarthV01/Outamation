#!/usr/bin/env python
"""Ask a question against a processed document index, or extract structured fields."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DEFAULT_TOP_K, INDEX_DIR
from src.extraction import DEFAULT_SCHEMA, extract_fields
from src.llm import GeminiConfigError, require_gemini_api_key
from src.rag import answer_question
from src.retrieval import DocumentIndex
from src.utils import latest_index_dir, setup_logging


def resolve_index_dir(cli_value: str | None) -> Path:
    if cli_value:
        path = Path(cli_value)
        return path if path.is_absolute() else ROOT / path
    latest = latest_index_dir(INDEX_DIR)
    if latest is None:
        raise FileNotFoundError(
            f"No index found under {INDEX_DIR}. "
            "Run: python scripts/process_document.py data/input/sample_mortgage.pdf"
        )
    return latest


def print_retrieval(retrieved: list[dict]) -> None:
    if not retrieved:
        print("No chunks retrieved.")
        return
    print("\nRetrieved excerpts:")
    for item in retrieved:
        pages = (
            str(item["page_start"])
            if item["page_start"] == item["page_end"]
            else f"{item['page_start']}-{item['page_end']}"
        )
        score = item.get("score")
        score_txt = f"  score={score:.4f}" if isinstance(score, float) else ""
        excerpt = item["text"].replace("\n", " ")
        if len(excerpt) > 280:
            excerpt = excerpt[:277] + "..."
        print(f"  - {item['chunk_id']}  pages={pages}{score_txt}")
        print(f"    {excerpt}")


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(
        description="Query a persisted FAISS index with RAG, or extract mortgage fields."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help='Question to ask, for example: "What is the loan amount?"',
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract the default mortgage field schema instead of answering one question.",
    )
    parser.add_argument("--index-dir", help="Directory created by process_document.py")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--json", action="store_true", help="Print raw JSON only")
    args = parser.parse_args()

    if not args.extract and not args.question:
        parser.error("Provide a question or pass --extract")

    try:
        index_dir = resolve_index_dir(args.index_dir)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    index = DocumentIndex()
    index.load(index_dir)

    try:
        require_gemini_api_key()
    except GeminiConfigError as exc:
        print(str(exc), file=sys.stderr)
        if args.question:
            print("\nRetrieval still ran. Relevant excerpts:")
            print_retrieval(
                [item.to_dict() for item in index.search(args.question, top_k=args.top_k)]
            )
        return 2

    if args.extract:
        payload = extract_fields(index, DEFAULT_SCHEMA, top_k=args.top_k)
    else:
        payload = answer_question(args.question, index, top_k=args.top_k)

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.extract:
        print("Structured extraction")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print(f"Question: {payload['question']}")
    print(f"Answer:   {payload['answer']}")
    sources = payload.get("sources") or []
    if sources:
        print("Sources:")
        for src in sources:
            page = src.get("page")
            extra = f"-{src['page_end']}" if src.get("page_end") and src["page_end"] != page else ""
            print(f"  - page {page}{extra}  ({src.get('chunk_id')})")
    print_retrieval(payload.get("retrieved") or [])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
