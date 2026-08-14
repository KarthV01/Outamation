"""Gemini client helpers. API keys are read from the environment only."""

from __future__ import annotations

import logging

from src.config import GEMINI_API_KEY, GEMINI_MODEL

logger = logging.getLogger(__name__)


class GeminiConfigError(RuntimeError):
    """Raised when Gemini cannot be used because the API key is missing."""


def require_gemini_api_key() -> str:
    key = (GEMINI_API_KEY or "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise GeminiConfigError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add a key "
            "from https://aistudio.google.com/apikey. Retrieval still works "
            "without Gemini; answer generation and field extraction do not."
        )
    return key


def generate_text(prompt: str, model: str | None = None) -> str:
    """Send a single prompt to Gemini and return the response text."""
    api_key = require_gemini_api_key()
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The google-genai package is not installed. "
            "Run: pip install -r requirements.txt"
        ) from exc

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model or GEMINI_MODEL,
        contents=prompt,
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("Gemini returned an empty response.")
    return text.strip()
