"""FAISS semantic search over chunk embeddings."""

from __future__ import annotations

import logging
from pathlib import Path

import faiss
import numpy as np

from src.config import DEFAULT_TOP_K, EMBEDDING_MODEL
from src.embeddings import EmbeddingService
from src.models import Chunk, SearchResult
from src.utils import load_json, save_json

logger = logging.getLogger(__name__)


class DocumentIndex:
    """
    Persistable FAISS index of document chunks.

    Embeddings come from LlamaIndex's HuggingFaceEmbedding wrapper.
    Vectors are stored in an inner-product FAISS index (cosine, because
    the default MiniLM embedder L2-normalizes vectors).
    """

    def __init__(self, embedder: EmbeddingService | None = None) -> None:
        self.embedder = embedder or EmbeddingService()
        self.chunks: list[Chunk] = []
        self._index: faiss.Index | None = None

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build an index from an empty chunk list.")
        self.chunks = list(chunks)
        texts = [chunk.text for chunk in self.chunks]
        logger.info("Embedding %s chunks", len(texts))
        vectors = self.embedder.embed_texts(texts, show_progress=True)
        if vectors.ndim != 2:
            raise RuntimeError("Embedding matrix must be 2-dimensional.")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self._index = index
        logger.info("FAISS index built (%s vectors, dim=%s)", index.ntotal, vectors.shape[1])

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        if self._index is None or not self.chunks:
            raise RuntimeError("Index is empty. Build or load an index first.")
        k = max(1, min(top_k, len(self.chunks)))
        query_vec = self.embedder.embed_query(query).reshape(1, -1)
        faiss.normalize_L2(query_vec)
        scores, ids = self._index.search(query_vec, k)
        results: list[SearchResult] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                SearchResult(
                    text=chunk.text,
                    document=chunk.document,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    chunk_id=chunk.chunk_id,
                    score=float(score),
                )
            )
        return results

    def save(self, persist_dir: str | Path) -> None:
        if self._index is None:
            raise RuntimeError("Nothing to save; build the index first.")
        dest = Path(persist_dir)
        dest.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(dest / "index.faiss"))
        save_json(dest / "chunks.json", [chunk.to_dict() for chunk in self.chunks])
        save_json(
            dest / "index_meta.json",
            {
                "embedding_model": EMBEDDING_MODEL,
                "dim": int(self._index.d),
                "ntotal": int(self._index.ntotal),
                "document": self.chunks[0].document if self.chunks else None,
            },
        )
        logger.info("Saved FAISS index to %s", dest)

    def load(self, persist_dir: str | Path) -> None:
        dest = Path(persist_dir)
        index_path = dest / "index.faiss"
        chunks_path = dest / "chunks.json"
        if not index_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                f"No persisted index found in {dest}. "
                "Run scripts/process_document.py first."
            )
        self._index = faiss.read_index(str(index_path))
        payload = load_json(chunks_path)
        self.chunks = [Chunk.from_dict(item) for item in payload]
        logger.info(
            "Loaded FAISS index from %s (%s vectors)", dest, self._index.ntotal
        )


def search(query: str, top_k: int = DEFAULT_TOP_K, index: DocumentIndex | None = None) -> list[SearchResult]:
    """Module-level helper matching the requested search(query, top_k=5) API."""
    if index is None:
        raise ValueError("Pass a loaded DocumentIndex via the index= argument.")
    return index.search(query, top_k=top_k)
