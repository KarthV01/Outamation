"""Retrieval-augmented question answering with Gemini."""

from __future__ import annotations

import logging
from typing import Any

from src.config import DEFAULT_TOP_K
from src.llm import generate_text
from src.models import SearchResult
from src.retrieval import DocumentIndex
from src.utils import parse_json_from_llm

logger = logging.getLogger(__name__)

QA_PROMPT = """You are a mortgage document analyst.

Answer the question using ONLY the retrieved context below.
If the context does not contain the answer, say you cannot find it in the provided pages.
Do not use outside knowledge. Do not invent numbers, names, dates, or terms.

Each context block is labeled with chunk_id and page numbers.

Question: {question}

Context:
{context}

Return valid JSON only, with this shape:
{{
  "answer": "short answer string",
  "used_chunk_ids": ["chunk_0"]
}}
"""


def format_context(results: list[SearchResult]) -> str:
    blocks = []
    for item in results:
        pages = (
            f"{item.page_start}"
            if item.page_start == item.page_end
            else f"{item.page_start}-{item.page_end}"
        )
        blocks.append(
            f"[chunk_id={item.chunk_id} | pages={pages} | document={item.document}]\n{item.text}"
        )
    return "\n\n".join(blocks)


def _sources_from_results(
    results: list[SearchResult], used_ids: list[str] | None
) -> list[dict[str, Any]]:
    wanted = set(used_ids or [])
    selected = [item for item in results if item.chunk_id in wanted] if wanted else list(results)
    if not selected:
        selected = list(results)
    sources = []
    seen: set[tuple[str, int]] = set()
    for item in selected:
        key = (item.chunk_id, item.page_start)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "page": item.page_start if item.page_start == item.page_end else item.page_start,
                "page_end": item.page_end,
                "chunk_id": item.chunk_id,
                "document": item.document,
            }
        )
    return sources


def answer_question(
    question: str,
    index: DocumentIndex,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """
    Retrieve top-k chunks and ask Gemini to answer from that context only.
    """
    results = index.search(question, top_k=top_k)
    if not results:
        return {
            "question": question,
            "answer": "No relevant passages were retrieved from the document index.",
            "sources": [],
            "retrieved": [],
        }

    prompt = QA_PROMPT.format(question=question, context=format_context(results))
    raw = generate_text(prompt)
    used_ids: list[str] | None
    try:
        parsed = parse_json_from_llm(raw)
        answer = str(parsed.get("answer", "")).strip() or raw.strip()
        used_ids = parsed.get("used_chunk_ids") or []
        if not isinstance(used_ids, list):
            used_ids = []
    except Exception:
        logger.warning("Gemini did not return valid JSON; using raw text as the answer.")
        answer = raw.strip()
        used_ids = None

    return {
        "question": question,
        "answer": answer,
        "sources": _sources_from_results(results, used_ids),
        "retrieved": [item.to_dict() for item in results],
    }
