"""Shared dataclasses for the document pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BoundingBox:
    """Optional OCR word/line geometry."""

    text: str
    box: list[list[float]]
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageContent:
    """Extracted text for a single PDF page."""

    page: int
    method: str
    text: str
    bboxes: list[BoundingBox] = field(default_factory=list)
    char_count: int = 0
    warning: str | None = None

    def __post_init__(self) -> None:
        self.char_count = len(self.text or "")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "page": self.page,
            "method": self.method,
            "text": self.text,
            "char_count": self.char_count,
        }
        if self.bboxes:
            payload["bboxes"] = [b.to_dict() for b in self.bboxes]
        if self.warning:
            payload["warning"] = self.warning
        return payload


@dataclass
class ProcessedDocument:
    """Full document after native extraction / OCR."""

    document: str
    pages: list[PageContent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document": self.document,
            "pages": [p.to_dict() for p in self.pages],
        }

    def combined_text(self) -> str:
        parts = []
        for page in self.pages:
            if page.text.strip():
                parts.append(f"[Page {page.page}]\n{page.text.strip()}")
        return "\n\n".join(parts)


@dataclass
class Chunk:
    """A RAG chunk with source metadata."""

    text: str
    document: str
    page_start: int
    page_end: int
    chunk_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            text=data["text"],
            document=data["document"],
            page_start=int(data["page_start"]),
            page_end=int(data["page_end"]),
            chunk_id=data["chunk_id"],
        )


@dataclass
class SearchResult:
    """A retrieved chunk plus similarity score."""

    text: str
    document: str
    page_start: int
    page_end: int
    chunk_id: str
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
