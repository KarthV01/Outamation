"""Image preprocessing before OCR (OpenCV + Pillow)."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from PIL import Image

from src.config import OCR_MIN_WIDTH


def to_bgr(image: np.ndarray | Image.Image) -> np.ndarray:
    """Normalize PIL / grayscale / RGB arrays to OpenCV BGR."""
    import cv2

    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def preprocess_for_ocr(
    image: np.ndarray | Image.Image,
    *,
    grayscale: bool = True,
    threshold: bool = False,
    upscale: bool = True,
    min_width: int = OCR_MIN_WIDTH,
) -> np.ndarray:
    """
    Apply light, lossless-leaning cleanup before OCR.

    Thresholding is optional because aggressive binarization can hurt
    already-clean renders. Upscaling small page images often helps Tesseract.
    """
    import cv2

    bgr = to_bgr(image)
    work = bgr

    if upscale and work.shape[1] < min_width:
        scale = min_width / float(work.shape[1])
        work = cv2.resize(
            work,
            (int(work.shape[1] * scale), int(work.shape[0] * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    if grayscale or threshold:
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        if threshold:
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            _, gray = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        return gray

    return work


def normalize_extracted_text(text: str) -> str:
    """Unicode-normalize and collapse noisy whitespace while keeping paragraphs."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = cleaned.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    collapsed = "\n".join(lines)
    while "\n\n\n" in collapsed:
        collapsed = collapsed.replace("\n\n\n", "\n\n")
    return collapsed.strip()
