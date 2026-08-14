#!/usr/bin/env python
"""Generate the fictional sample mortgage PDF and OCR ground-truth image."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sample_pdf import create_sample_mortgage_pdf
from src.utils import setup_logging


def main() -> int:
    setup_logging()
    artifacts = create_sample_mortgage_pdf()
    print(f"Wrote {artifacts['pdf']}")
    print(f"Wrote {artifacts['ocr_image']}")
    print("Wrote data/eval/ocr_ground_truth.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
