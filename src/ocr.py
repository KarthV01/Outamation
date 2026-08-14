"""Tesseract and PaddleOCR wrappers with graceful dependency checks."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

# PaddlePaddle 3.x on Windows can fail inside oneDNN / PIR. These flags must be
# set before `import paddle` / `import paddleocr`.
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_onednn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("FLAGS_enable_pir_in_executor", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
from PIL import Image

from src.config import DEFAULT_OCR_ENGINE, TESSERACT_CMD
from src.models import BoundingBox
from src.preprocessing import preprocess_for_ocr, to_bgr

logger = logging.getLogger(__name__)

_PADDLE_ENGINE: Any = None


class OCRDependencyError(RuntimeError):
    """Raised when a requested OCR engine is not available on this machine."""


def tesseract_cmd() -> str | None:
    """Return a usable Tesseract executable path, if one exists."""
    if TESSERACT_CMD:
        candidate = Path(TESSERACT_CMD)
        if candidate.exists():
            return str(candidate)
        logger.warning("TESSERACT_CMD is set but the file does not exist: %s", TESSERACT_CMD)

    found = shutil.which("tesseract")
    if found:
        return found

    windows_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if windows_default.exists():
        return str(windows_default)
    return None


def tesseract_available() -> bool:
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False
    return tesseract_cmd() is not None


def paddle_available() -> bool:
    try:
        import paddleocr  # noqa: F401
    except ImportError:
        return False
    return True


def tesseract_status_message() -> str:
    if tesseract_available():
        return f"Tesseract is available at {tesseract_cmd()}"
    if shutil.which("tesseract") is None and tesseract_cmd() is None:
        return (
            "Tesseract is not installed or not on PATH. Install it from "
            "https://github.com/tesseract-ocr/tesseract and/or set TESSERACT_CMD "
            "in your .env file (Windows example: "
            r"C:\Program Files\Tesseract-OCR\tesseract.exe)."
        )
    return "pytesseract is not installed. Run: pip install -r requirements.txt"


def paddle_status_message() -> str:
    if paddle_available():
        return "PaddleOCR is importable."
    return (
        "PaddleOCR is not installed. The preferred pipeline OCR engine is PaddleOCR. "
        "Install with: pip install paddleocr paddlepaddle. "
        "If installation fails on your platform, Tesseract can still be used."
    )


def resolve_engine(preferred: str | None = None) -> str:
    """Pick an available OCR engine. Preferred production engine is PaddleOCR."""
    choice = (preferred or DEFAULT_OCR_ENGINE).lower()
    if choice == "auto":
        if paddle_available():
            return "paddleocr"
        if tesseract_available():
            return "tesseract"
        raise OCRDependencyError(
            "No OCR engine is available. "
            + paddle_status_message()
            + " "
            + tesseract_status_message()
        )
    if choice == "paddleocr":
        if paddle_available():
            return "paddleocr"
        if tesseract_available():
            logger.warning(
                "PaddleOCR is not available; falling back to Tesseract. %s",
                paddle_status_message(),
            )
            return "tesseract"
        raise OCRDependencyError(paddle_status_message() + " " + tesseract_status_message())
    if choice == "tesseract":
        if tesseract_available():
            return "tesseract"
        raise OCRDependencyError(tesseract_status_message())
    raise ValueError(f"Unknown OCR engine '{preferred}'. Use paddleocr, tesseract, or auto.")


def _configure_tesseract() -> Any:
    import pytesseract

    cmd = tesseract_cmd()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


def _get_paddle() -> Any:
    global _PADDLE_ENGINE
    if _PADDLE_ENGINE is not None:
        return _PADDLE_ENGINE
    import inspect

    from paddleocr import PaddleOCR

    params = inspect.signature(PaddleOCR.__init__).parameters
    kwargs: dict[str, Any] = {"lang": "en", "enable_mkldnn": False}
    if "use_angle_cls" in params:
        kwargs["use_angle_cls"] = True
    if "show_log" in params:
        kwargs["show_log"] = False
    if "use_gpu" in params:
        kwargs["use_gpu"] = False
    if "device" in params:
        kwargs["device"] = "cpu"
    if "use_doc_orientation_classify" in params:
        kwargs["use_doc_orientation_classify"] = False
    if "use_doc_unwarping" in params:
        kwargs["use_doc_unwarping"] = False
    if "use_textline_orientation" in params:
        kwargs["use_textline_orientation"] = False
    try:
        _PADDLE_ENGINE = PaddleOCR(**kwargs)
    except TypeError:
        kwargs.pop("enable_mkldnn", None)
        _PADDLE_ENGINE = PaddleOCR(**kwargs)
    return _PADDLE_ENGINE


def _paddle_ocr_raw(image: np.ndarray) -> Any:
    engine = _get_paddle()
    # PaddleOCR 3.x: ocr() is an alias that forwards to predict().
    # PaddleOCR 2.x: ocr(image, cls=True).
    if hasattr(engine, "predict"):
        return engine.predict(image)
    try:
        return engine.ocr(image, cls=True)
    except TypeError:
        return engine.ocr(image)


def _parse_paddle_result(result: Any) -> tuple[str, list[BoundingBox]]:
    """Normalize PaddleOCR 2.x and 3.x result payloads."""
    lines: list[str] = []
    boxes: list[BoundingBox] = []

    if result is None:
        return "", []

    # PaddleOCR 3.x predict() often returns a list of dicts.
    if isinstance(result, list) and result and isinstance(result[0], dict):
        for item in result:
            texts = item.get("rec_texts") or item.get("rec_text") or []
            scores = item.get("rec_scores") or item.get("rec_score") or []
            polys = item.get("rec_polys") or item.get("dt_polys") or []
            for idx, text in enumerate(texts):
                if not text:
                    continue
                lines.append(str(text))
                poly = polys[idx] if idx < len(polys) else []
                score = float(scores[idx]) if idx < len(scores) else None
                box = poly.tolist() if hasattr(poly, "tolist") else poly
                boxes.append(
                    BoundingBox(
                        text=str(text),
                        box=box if isinstance(box, list) else [],
                        confidence=score,
                    )
                )
        return "\n".join(lines).strip(), boxes

    # PaddleOCR 2.x: result[0] -> list of [box, (text, conf)]
    pages = result
    if pages and pages[0] is not None and isinstance(pages[0], list):
        detections = pages[0]
    else:
        detections = pages if isinstance(pages, list) else []

    for det in detections or []:
        if not det:
            continue
        box, payload = det[0], det[1]
        if isinstance(payload, (list, tuple)):
            text = str(payload[0])
            conf = float(payload[1]) if len(payload) > 1 else None
        else:
            text = str(payload)
            conf = None
        if text.strip():
            lines.append(text)
            box_list = box.tolist() if hasattr(box, "tolist") else box
            boxes.append(
                BoundingBox(
                    text=text,
                    box=box_list if isinstance(box_list, list) else [],
                    confidence=conf,
                )
            )
    return "\n".join(lines).strip(), boxes


def ocr_with_tesseract(
    image: np.ndarray | Image.Image,
    *,
    threshold: bool = False,
) -> tuple[str, list[BoundingBox]]:
    pytesseract = _configure_tesseract()
    prepared = preprocess_for_ocr(image, grayscale=True, threshold=threshold)
    if prepared.ndim == 2:
        pil_image = Image.fromarray(prepared)
    else:
        import cv2

        rgb = cv2.cvtColor(to_bgr(prepared), cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
    text = pytesseract.image_to_string(pil_image) or ""
    return text.strip(), []


def ocr_with_paddle(
    image: np.ndarray | Image.Image,
    *,
    threshold: bool = False,
) -> tuple[str, list[BoundingBox]]:
    prepared = preprocess_for_ocr(image, grayscale=False, threshold=threshold)
    if prepared.ndim == 2:
        import cv2

        bgr = cv2.cvtColor(prepared, cv2.COLOR_GRAY2BGR)
    else:
        bgr = to_bgr(prepared)
    raw = _paddle_ocr_raw(bgr)
    return _parse_paddle_result(raw)


def ocr_image(
    image: np.ndarray | Image.Image,
    engine: str | None = None,
    *,
    threshold: bool = False,
) -> tuple[str, str, list[BoundingBox]]:
    """
    Run OCR with the requested engine.

    Returns (text, engine_used, bboxes).
    """
    resolved = resolve_engine(engine)
    if resolved == "paddleocr":
        text, boxes = ocr_with_paddle(image, threshold=threshold)
        return text, "paddleocr", boxes
    text, boxes = ocr_with_tesseract(image, threshold=threshold)
    return text, "tesseract", boxes
