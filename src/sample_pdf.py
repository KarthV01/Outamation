"""Deterministic fictional mortgage PDF used for local demos and tests."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from src.config import EVAL_DIR, INPUT_DIR, ROOT_DIR
from src.utils import save_json

BORROWER = "Jordan Avery"
PROPERTY = "1428 Willow Creek Drive, Austin, Texas 78701"
LOAN_AMOUNT = "$425,000"
INTEREST_RATE = "6.375%"
LOAN_TERM = "30 years"
LENDER = "Summit National Mortgage, LLC"
CLOSING_DATE = "March 14, 2025"
LOAN_NUMBER = "SNM-2025-44107"
MONTHLY_PI = "$2,650.41"

SCANNED_ADDENDUM = (
    "OCCUPANCY AND PREPAYMENT ADDENDUM\n\n"
    "Borrower Jordan Avery agrees to occupy 1428 Willow Creek Drive, Austin, "
    "Texas 78701 as a primary residence within 60 days after closing on "
    "March 14, 2025.\n\n"
    "This 30-year fixed-rate loan in the principal amount of $425,000 may be "
    "prepaid in whole or in part at any time without a prepayment penalty.\n\n"
    "The note rate is 6.375 percent. The lender is Summit National Mortgage, LLC. "
    "Loan number SNM-2025-44107."
)

PAGES: list[tuple[str, str]] = [
    (
        "Loan Snapshot",
        (
            "FICTIONAL SAMPLE DOCUMENT FOR RESEARCH AND PORTFOLIO USE ONLY.\n"
            "This file is not a real mortgage instrument.\n\n"
            f"Lender: {LENDER}\n"
            f"Loan Number: {LOAN_NUMBER}\n"
            "Loan Type: 30-year fixed-rate conventional purchase loan\n\n"
            f"Principal Loan Amount: {LOAN_AMOUNT}\n"
            f"Interest Rate: {INTEREST_RATE}\n"
            f"Loan Term: {LOAN_TERM} (360 monthly payments)\n"
            f"Estimated Monthly Principal and Interest: {MONTHLY_PI}\n"
            f"Closing Date: {CLOSING_DATE}\n"
        ),
    ),
    (
        "Borrower and Property",
        (
            "Parties and collateral\n\n"
            f"Borrower Name: {BORROWER}\n"
            "Borrower Status: Individual\n"
            "Co-Borrower: None\n\n"
            f"Subject Property Address: {PROPERTY}\n"
            "Property Type: Single-family residence\n"
            "Occupancy: Primary residence\n"
            "Purpose of Loan: Purchase of the subject property\n"
        ),
    ),
    (
        "Promissory Note Terms",
        (
            "PROMISSORY NOTE (SAMPLE)\n\n"
            f"In return for a loan received from {LENDER}, Borrower {BORROWER} "
            f"promises to pay the principal sum of {LOAN_AMOUNT} plus interest.\n\n"
            f"Interest will be charged on unpaid principal at the yearly rate of "
            f"{INTEREST_RATE} until the full amount of principal has been paid.\n\n"
            f"The loan term is {LOAN_TERM}. Payments are due on the first day of "
            "each month, beginning May 1, 2025.\n\n"
            "If the borrower pays the loan early, there is no prepayment penalty "
            "under this sample note."
        ),
    ),
    (
        "Closing Disclosure Excerpt",
        (
            "CLOSING DISCLOSURE — LOAN TERMS (SAMPLE)\n\n"
            f"Loan Amount: {LOAN_AMOUNT}\n"
            f"Interest Rate: {INTEREST_RATE}\n"
            f"Monthly Principal & Interest: {MONTHLY_PI}\n"
            "Prepayment Penalty: No\n"
            "Balloon Payment: No\n\n"
            "Closing Cost Summary (illustrative only)\n"
            "Origination charges | $3,200\n"
            "Services borrower did not shop for | $1,145\n"
            "Taxes and other government fees | $2,010\n"
            "Prepaid interest (15 days) | $1,115.75\n"
        ),
    ),
    (
        "Servicing and Contacts",
        (
            "LOAN SERVICING DISCLOSURE (SAMPLE)\n\n"
            f"The originating lender is {LENDER}. The lender may assign servicing "
            "after closing.\n\n"
            "Questions about the principal balance, interest rate, or payment "
            f"schedule should reference loan number {LOAN_NUMBER}.\n\n"
            f"The closing date for this transaction is {CLOSING_DATE}. "
            f"The secured property is {PROPERTY}."
        ),
    ),
]


def _add_text_page(doc: fitz.Document, title: str, body: str) -> None:
    page = doc.new_page(width=612, height=792)
    header = fitz.Rect(54, 48, 558, 88)
    page.insert_textbox(
        header,
        title.upper(),
        fontsize=14,
        fontname="helv",
        align=0,
    )
    page.insert_textbox(
        fitz.Rect(54, 100, 558, 740),
        body,
        fontsize=11,
        fontname="helv",
        align=0,
    )
    page.insert_text((54, 770), "Sample mortgage packet — not a legal document", fontsize=8)


def _pixmap_from_text(text: str, dpi: int = 160) -> tuple[fitz.Document, fitz.Pixmap]:
    tmp = fitz.open()
    page = tmp.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(54, 54, 558, 738),
        text,
        fontsize=12,
        fontname="helv",
    )
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    return tmp, pix


def _add_image_only_page(doc: fitz.Document, pix: fitz.Pixmap) -> None:
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, pixmap=pix)


def create_sample_mortgage_pdf(
    pdf_path: str | Path | None = None,
    image_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write the sample PDF, a scanned-page PNG, and OCR ground truth."""
    pdf_dest = Path(pdf_path) if pdf_path else INPUT_DIR / "sample_mortgage.pdf"
    image_dest = (
        Path(image_path) if image_path else EVAL_DIR / "ocr_samples" / "scanned_addendum.png"
    )
    pdf_dest.parent.mkdir(parents=True, exist_ok=True)
    image_dest.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    for title, body in PAGES:
        _add_text_page(doc, title, body)

    tmp, pix = _pixmap_from_text(SCANNED_ADDENDUM)
    try:
        pix.save(str(image_dest))
        _add_image_only_page(doc, pix)
    finally:
        tmp.close()

    _add_text_page(
        doc,
        "Signatures",
        (
            f"IN WITNESS WHEREOF, Borrower {BORROWER} has executed this sample "
            f"package as of {CLOSING_DATE}.\n\n"
            f"Borrower: {BORROWER}\n"
            f"Lender: {LENDER}\n"
            f"Principal amount acknowledged: {LOAN_AMOUNT}\n"
        ),
    )

    doc.save(pdf_dest)
    doc.close()

    relative_image = image_dest
    try:
        relative_image = image_dest.resolve().relative_to(ROOT_DIR)
    except ValueError:
        relative_image = image_dest

    save_json(
        EVAL_DIR / "ocr_ground_truth.json",
        [
            {
                "image": relative_image.as_posix(),
                "source_page": 6,
                "ground_truth": SCANNED_ADDENDUM,
            }
        ],
    )
    return {"pdf": pdf_dest, "ocr_image": image_dest}
