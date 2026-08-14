"""Split processed pages into overlapping chunks for RAG."""

from __future__ import annotations

import re

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.models import Chunk, PageContent, ProcessedDocument


def _split_overlong(text: str, page: int, max_size: int) -> list[tuple[int, str]]:
    """Split a long paragraph on sentence boundaries, then on spaces if needed."""
    if len(text) <= max_size:
        return [(page, text)]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[tuple[int, str]] = []
    buf = ""
    for sentence in sentences:
        candidate = f"{buf} {sentence}".strip() if buf else sentence
        if len(candidate) <= max_size:
            buf = candidate
            continue
        if buf:
            pieces.append((page, buf))
        if len(sentence) <= max_size:
            buf = sentence
        else:
            start = 0
            while start < len(sentence):
                pieces.append((page, sentence[start : start + max_size]))
                start += max_size
            buf = ""
    if buf:
        pieces.append((page, buf))
    return pieces


def _units_from_pages(pages: list[PageContent], max_size: int) -> list[tuple[int, str]]:
    units: list[tuple[int, str]] = []
    for page in pages:
        text = (page.text or "").strip()
        if not text:
            continue
        paragraphs = re.split(r"\n\s*\n", text)
        for para in paragraphs:
            collapsed = re.sub(r"\s+", " ", para).strip()
            if collapsed:
                units.extend(_split_overlong(collapsed, page.page, max_size))
    return units


def chunk_pages(
    pages: list[PageContent],
    document: str,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Build overlapping character windows over page text.

    Each chunk records page_start / page_end so retrieval can cite sources.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    units = _units_from_pages(pages, max_size=chunk_size)
    if not units:
        return []

    # Character stream plus a parallel page map.
    chars: list[str] = []
    page_of: list[int] = []
    for idx, (page_num, text) in enumerate(units):
        if idx > 0:
            chars.append(" ")
            page_of.append(page_num)
        for ch in text:
            chars.append(ch)
            page_of.append(page_num)

    full = "".join(chars)
    chunks: list[Chunk] = []
    start = 0
    chunk_index = 0
    n = len(full)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window = full[start:end]
            snap = window.rfind(" ")
            if snap >= chunk_size // 4:
                end = start + snap
        text = full[start:end].strip()
        if text:
            span = page_of[start:end] or [units[0][0]]
            chunks.append(
                Chunk(
                    text=text,
                    document=document,
                    page_start=min(span),
                    page_end=max(span),
                    chunk_id=f"chunk_{chunk_index}",
                )
            )
            chunk_index += 1
        if end >= n:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def chunk_document(
    processed: ProcessedDocument,
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Chunk a ProcessedDocument."""
    return chunk_pages(
        processed.pages,
        processed.document,
        chunk_size=chunk_size,
        overlap=overlap,
    )
