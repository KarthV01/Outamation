"""PDF native-text routing and metadata tests."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
import pytest

from src.models import PageContent
from src.pdf_parser import is_native_text_usable, parse_pdf
from src.preprocessing import normalize_extracted_text


def _text_pdf(path: Path, text: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(page.rect + (36, 36, -36, -36), text, fontsize=12)
    doc.save(path)
    doc.close()
    return path


def _image_only_pdf(path: Path, text: str) -> Path:
    tmp = fitz.open()
    page = tmp.new_page()
    page.insert_textbox(page.rect + (36, 36, -36, -36), text, fontsize=14)
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    tmp.close()

    doc = fitz.open()
    out = doc.new_page()
    out.insert_image(out.rect, pixmap=pix)
    doc.save(path)
    doc.close()
    return path


def test_native_text_usable_rejects_short_and_garbled() -> None:
    assert not is_native_text_usable("")
    assert not is_native_text_usable("Page 3")
    assert not is_native_text_usable("(cid:12) " * 10)
    sample = (
        "This promissory note is made by Jordan Avery in the principal amount of "
        "four hundred twenty-five thousand dollars."
    )
    assert is_native_text_usable(sample)


def test_parse_native_pdf_uses_pymupdf(tmp_path: Path) -> None:
    pdf = _text_pdf(
        tmp_path / "native.pdf",
        "Principal Loan Amount: $425,000. The lender is Summit National Mortgage, LLC. "
        "This is a thirty year fixed rate conventional purchase loan for the subject property.",
    )
    processed = parse_pdf(pdf, ocr_engine="tesseract")
    assert processed.document == "native.pdf"
    assert len(processed.pages) == 1
    page = processed.pages[0]
    assert page.page == 1
    assert page.method == "native"
    assert "425,000" in page.text
    assert page.char_count == len(page.text)


def test_image_page_routes_to_ocr(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_ocr(image, engine=None, threshold=False):
        return "OCR recovered loan amount $425,000", "paddleocr", []

    monkeypatch.setattr("src.pdf_parser.ocr_image", fake_ocr)
    pdf = _image_only_pdf(
        tmp_path / "scan.pdf",
        "This text is painted as an image so native extraction should fail.",
    )
    processed = parse_pdf(pdf, ocr_engine="paddleocr")
    assert processed.pages[0].method == "paddleocr"
    assert "425,000" in processed.pages[0].text


def test_normalize_preserves_paragraphs() -> None:
    text = "Loan Amount:\t$425,000\r\n\r\n\r\nLender: Summit"
    cleaned = normalize_extracted_text(text)
    assert "\t" not in cleaned
    assert "\r" not in cleaned
    assert "Loan Amount: $425,000" in cleaned
    assert cleaned.count("\n\n") == 1


def test_page_content_metadata() -> None:
    page = PageContent(page=4, method="native", text="hello")
    payload = page.to_dict()
    assert payload["page"] == 4
    assert payload["method"] == "native"
    assert payload["char_count"] == 5
