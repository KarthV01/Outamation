"""PDF page routing: native PyMuPDF text first, OCR only when needed."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pymupdf as fitz

from src.config import NATIVE_TEXT_MIN_ALNUM_RATIO, NATIVE_TEXT_MIN_CHARS, OCR_DPI
from src.models import PageContent, ProcessedDocument
from src.ocr import OCRDependencyError, ocr_image
from src.preprocessing import normalize_extracted_text

logger = logging.getLogger(__name__)


def is_native_text_usable(
    text: str,
    *,
    min_chars: int = NATIVE_TEXT_MIN_CHARS,
    min_alnum_ratio: float = NATIVE_TEXT_MIN_ALNUM_RATIO,
) -> bool:
    """
    Decide whether PyMuPDF/pdfplumber text is enough to skip OCR.

    Native extraction is preferred: it is faster, preserves characters more
    faithfully than OCR, and avoids introducing recognition errors. OCR is
    reserved for scans, image-only pages, and garbled embedded fonts.
    """
    cleaned = (text or "").strip()
    if len(cleaned) < min_chars:
        return False
    if cleaned.count("(cid:") >= 5:
        return False
    alnum = sum(ch.isalnum() for ch in cleaned)
    if alnum / max(len(cleaned), 1) < min_alnum_ratio:
        return False
    letters = sum(ch.isalpha() for ch in cleaned)
    if letters < 20:
        return False
    return True


def _pdfplumber_page_text(pdf_path: Path, page_index: int) -> str:
    """Optional second-pass native extraction, including simple tables."""
    try:
        import pdfplumber
    except ImportError:
        return ""

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if page_index >= len(pdf.pages):
                return ""
            page = pdf.pages[page_index]
            text = page.extract_text() or ""
            tables = page.extract_tables() or []
            table_lines: list[str] = []
            for table in tables:
                for row in table:
                    cells = [(cell or "").strip() for cell in row]
                    if any(cells):
                        table_lines.append(" | ".join(cells))
            if table_lines:
                extra = "\n".join(table_lines)
                if extra not in text:
                    text = f"{text}\n{extra}".strip()
            return text
    except Exception as exc:  # pdfplumber can fail on odd encodings
        logger.debug("pdfplumber failed on page %s: %s", page_index + 1, exc)
        return ""


def _choose_native_text(fitz_text: str, plumber_text: str) -> str:
    candidates = [fitz_text or "", plumber_text or ""]
    usable = [t for t in candidates if is_native_text_usable(t)]
    if usable:
        return max(usable, key=len)
    return max(candidates, key=len)


def render_page_image(page: fitz.Page, dpi: int = OCR_DPI) -> np.ndarray:
    """Render a PDF page to an RGB numpy array."""
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8)
    arr = arr.reshape(pix.height, pix.width, pix.n)
    return arr.copy()


def parse_pdf(
    pdf_path: str | Path,
    *,
    ocr_engine: str = "paddleocr",
    dpi: int = OCR_DPI,
) -> ProcessedDocument:
    """
    Extract text from every page of a PDF.

    For each page:
      1. Try native text (PyMuPDF, then pdfplumber if useful).
      2. If the text is insufficient, render the page and OCR it.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = fitz.open(path)
    try:
        if doc.is_encrypted:
            try:
                if not doc.authenticate(""):
                    raise RuntimeError(
                        f"PDF is encrypted and cannot be opened without a password: {path.name}"
                    )
            except Exception as exc:
                raise RuntimeError(
                    f"PDF is encrypted and cannot be opened without a password: {path.name}"
                ) from exc

        pages: list[PageContent] = []
        total = doc.page_count
        logger.info("Parsing %s (%s pages)", path.name, total)

        try:
            from tqdm import tqdm
        except ImportError:
            def tqdm(iterable, **kwargs):  # type: ignore[misc]
                return iterable

        for index in tqdm(range(total), desc=path.name, unit="page"):
            page = doc.load_page(index)
            page_number = index + 1
            fitz_text = page.get_text("text") or ""
            plumber_text = ""
            if not is_native_text_usable(fitz_text):
                plumber_text = _pdfplumber_page_text(path, index)
            native = _choose_native_text(fitz_text, plumber_text)

            if is_native_text_usable(native):
                pages.append(
                    PageContent(
                        page=page_number,
                        method="native",
                        text=normalize_extracted_text(native),
                    )
                )
                if page_number == 1 or page_number == total or page_number % 10 == 0:
                    logger.info(
                        "Page %s/%s method=native chars=%s",
                        page_number,
                        total,
                        len(native),
                    )
                continue

            warning = None
            method = "ocr_unavailable"
            text = ""
            bboxes = []
            try:
                image = render_page_image(page, dpi=dpi)
                text, method, bboxes = ocr_image(image, engine=ocr_engine)
                text = normalize_extracted_text(text)
            except OCRDependencyError as exc:
                warning = str(exc)
                logger.warning("Page %s: OCR unavailable (%s)", page_number, exc)
                text = normalize_extracted_text(native)
                method = "native_insufficient"
            except Exception as exc:
                warning = f"OCR failed: {exc}"
                logger.warning("Page %s: OCR failed: %s", page_number, exc)
                text = normalize_extracted_text(native)
                method = "ocr_failed"

            pages.append(
                PageContent(
                    page=page_number,
                    method=method,
                    text=text,
                    bboxes=bboxes,
                    warning=warning,
                )
            )
            logger.info(
                "Page %s/%s method=%s chars=%s",
                page_number,
                total,
                method,
                len(text),
            )

        return ProcessedDocument(document=path.name, pages=pages)
    finally:
        doc.close()


def page_has_native_text(page: fitz.Page) -> bool:
    """Convenience wrapper used by tests."""
    return is_native_text_usable(page.get_text("text") or "")
