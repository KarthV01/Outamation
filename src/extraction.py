"""Structured mortgage-field extraction via retrieval + Gemini."""

from __future__ import annotations

import logging
from typing import Any

from src.llm import generate_text
from src.rag import format_context
from src.retrieval import DocumentIndex
from src.utils import parse_json_from_llm

logger = logging.getLogger(__name__)

DEFAULT_SCHEMA: dict[str, None] = {
    "borrower_name": None,
    "property_address": None,
    "loan_amount": None,
    "interest_rate": None,
    "loan_term": None,
    "lender": None,
    "closing_date": None,
}

EXTRACT_PROMPT = """You are a mortgage document analyst extracting fields from retrieved context.

Fill the schema using ONLY the context. If a field is not clearly present, use null.
Do not guess. Do not use outside knowledge.

For each field return:
{{"value": string or null, "page": integer or null, "chunk_id": string or null}}

Schema fields: {fields}

Question / extraction target: populate every schema field.

Context:
{context}

Return valid JSON only, an object whose keys are exactly the schema fields.
"""


def _merge_results(groups: list[list[Any]], limit: int) -> list[Any]:
    seen: set[str] = set()
    merged = []
    for group in groups:
        for item in group:
            if item.chunk_id in seen:
                continue
            seen.add(item.chunk_id)
            merged.append(item)
            if len(merged) >= limit:
                return merged
    return merged


def extract_fields(
    index: DocumentIndex,
    schema: dict[str, Any] | None = None,
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Populate a known schema from the indexed document.

    Missing fields are returned as {"value": null, "page": null}.
    """
    schema = dict(schema or DEFAULT_SCHEMA)
    field_names = list(schema.keys())
    queries = [
        "borrower name property address loan amount interest rate loan term lender closing date",
        *[name.replace("_", " ") for name in field_names],
    ]
    groups = [index.search(query, top_k=top_k) for query in queries]
    results = _merge_results(groups, limit=max(top_k * 2, 8))

    empty = {
        field: {"value": None, "page": None, "chunk_id": None} for field in field_names
    }
    if not results:
        return empty

    prompt = EXTRACT_PROMPT.format(
        fields=", ".join(field_names),
        context=format_context(results),
    )
    raw = generate_text(prompt)
    try:
        parsed = parse_json_from_llm(raw)
    except Exception:
        logger.warning("Field extraction did not return valid JSON.")
        return empty

    page_by_chunk = {item.chunk_id: item.page_start for item in results}
    output: dict[str, Any] = {}
    for field in field_names:
        item = parsed.get(field, None)
        value = None
        page = None
        chunk_id = None
        if isinstance(item, dict):
            value = item.get("value")
            page = item.get("page")
            chunk_id = item.get("chunk_id")
        elif item not in (None, ""):
            value = item
        if value in ("", "null", "None"):
            value = None
        if chunk_id in page_by_chunk and page is None:
            page = page_by_chunk[chunk_id]
        if value is None:
            page = None
            chunk_id = None
        output[field] = {"value": value, "page": page, "chunk_id": chunk_id}
    return output
