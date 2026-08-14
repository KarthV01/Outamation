"""Shared test helpers."""

from __future__ import annotations

import hashlib

import numpy as np


class TinyEmbedder:
    """Deterministic bag-of-tokens embedder so retrieval tests stay offline."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in (text or "").lower().split():
            digest = hashlib.md5(token.encode("utf-8")).hexdigest()
            idx = int(digest, 16) % self.dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm:
            vec /= norm
        return vec.tolist()

    def get_text_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    def get_query_embedding(self, text: str) -> list[float]:
        return self._vector(text)

    def get_text_embedding_batch(
        self, texts: list[str], show_progress: bool = False
    ) -> list[list[float]]:
        return [self._vector(text) for text in texts]
