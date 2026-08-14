"""LlamaIndex HuggingFace embeddings used to vectorize chunks and queries."""

from __future__ import annotations

import logging
from typing import Any, Protocol, Sequence

import numpy as np

from src.config import EMBEDDING_DIM, EMBEDDING_MODEL

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def get_text_embedding(self, text: str) -> Sequence[float]: ...

    def get_query_embedding(self, text: str) -> Sequence[float]: ...

    def get_text_embedding_batch(
        self, texts: list[str], show_progress: bool = False
    ) -> list[Sequence[float]]: ...


def _load_llama_index_embedder(model_name: str = EMBEDDING_MODEL) -> Any:
    """Load the default LlamaIndex HuggingFace embedding model (lazy import)."""
    try:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    except ImportError as exc:
        raise RuntimeError(
            "llama-index-embeddings-huggingface is not installed. "
            "Run: pip install -r requirements.txt"
        ) from exc

    logger.info("Loading embedding model %s (first run may download weights)", model_name)
    try:
        return HuggingFaceEmbedding(model_name=model_name, normalize=True)
    except TypeError:
        return HuggingFaceEmbedding(model_name=model_name)


class EmbeddingService:
    """Thin wrapper around a LlamaIndex embedding model (or a test double)."""

    def __init__(self, model: Embedder | None = None, dim: int | None = None) -> None:
        self._model = model
        self._dim = dim

    @property
    def model(self) -> Embedder:
        if self._model is None:
            self._model = _load_llama_index_embedder()
            if self._dim is None:
                self._dim = EMBEDDING_DIM
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            probe = np.asarray(self.embed_query("dimension probe"), dtype=np.float32)
            self._dim = int(probe.shape[0])
        return self._dim

    def embed_query(self, text: str) -> np.ndarray:
        vector = np.asarray(self.model.get_query_embedding(text), dtype=np.float32)
        return np.ascontiguousarray(vector)

    def embed_texts(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch_fn = getattr(self.model, "get_text_embedding_batch", None)
        if callable(batch_fn):
            vectors = batch_fn(texts, show_progress=show_progress)
        else:
            vectors = [self.model.get_text_embedding(text) for text in texts]
        arr = np.asarray(vectors, dtype=np.float32)
        return np.ascontiguousarray(arr)
