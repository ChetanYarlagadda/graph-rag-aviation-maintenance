"""Vector retrieval (BGE-small + FAISS), BM25 and reciprocal rank fusion over the chunked handbook."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import bm25s
import faiss
import numpy as np
import Stemmer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # BGE v1.5 retrieval instruction
MAX_SEQ_LENGTH = 512
RRF_K = 60

Ranked = list[tuple[int, float]]  # (row in the chunk list, score), best first


def texts_key(texts: list[str]) -> str:
    """Short hash of a list of texts (used in cache file names)."""
    h = hashlib.sha1()
    for t in texts:
        h.update(t.encode())
        h.update(b"\x00")
    return h.hexdigest()[:12]


def top_k(scores: np.ndarray, k: int) -> Ranked:
    """Top-k rows of a score vector, ties broken by row order; rows with score <= 0 are dropped."""
    order = np.lexsort((np.arange(len(scores)), -scores))[:k]
    return [(int(i), float(scores[i])) for i in order if scores[i] > 0]


class BM25Index:
    """Okapi BM25 (bm25s defaults: k1=1.5, b=0.75) with English stemming and stopwords."""

    def __init__(self, texts: list[str]) -> None:
        self.stemmer = Stemmer.Stemmer("english")
        self.model = bm25s.BM25()
        self.model.index(bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, show_progress=False),
                         show_progress=False)
        self.n = len(texts)

    def scores(self, query: str) -> np.ndarray:
        terms = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False)[0]
        if not terms:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.model.get_scores(terms), dtype=np.float32)

    def search(self, query: str, k: int) -> Ranked:
        return top_k(self.scores(query), k)


class Encoder:
    """Sentence Transformers bi-encoder; fp16 on the GPU, fp32 on the CPU."""

    def __init__(self, model_id: str = EMBED_MODEL, device: str | None = None) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(2)
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = {"dtype": torch.float16} if self.device == "cuda" else {}
        self.precision = "fp16" if self.device == "cuda" else "fp32"
        self.model = SentenceTransformer(model_id, device=self.device, model_kwargs=kwargs)
        self.model.max_seq_length = MAX_SEQ_LENGTH

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        emb = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        return self.encode([QUERY_PREFIX + q for q in queries])


def encode_cached(encoder: Encoder, texts: list[str], cache_dir: Path, kind: str = "passage") -> tuple[np.ndarray, float]:
    """Embeddings of exactly these texts (passages, or queries with the BGE prefix), cached by model and text hash.

    Returns the matrix and the seconds spent encoding (0 on a cache hit).
    """
    name = f"emb__{kind}__{encoder.model_id.replace('/', '--')}__{MAX_SEQ_LENGTH}__{encoder.precision}__{texts_key(texts)}.npy"
    path = cache_dir / name
    if path.exists():
        return np.load(path), 0.0
    t0 = time.perf_counter()
    emb = encoder.encode_queries(texts) if kind == "query" else encoder.encode(texts)
    secs = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb, secs


class DenseIndex:
    """Exact cosine search (``IndexFlatIP`` on normalised vectors)."""

    def __init__(self, emb: np.ndarray) -> None:
        self.emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(self.emb)

    def search(self, q: np.ndarray, k: int) -> Ranked:
        scores, idx = self.index.search(np.ascontiguousarray(q.reshape(1, -1), dtype=np.float32), min(k, self.index.ntotal))
        return [(int(i), float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]

    def all_scores(self, q: np.ndarray) -> np.ndarray:
        """Cosine similarity of the query with every chunk."""
        return self.emb @ q.reshape(-1).astype(np.float32)


def rrf(runs: list[Ranked], k: int = RRF_K, depth: int = 100) -> Ranked:
    """Reciprocal rank fusion: score(d) = sum over runs of 1 / (k + rank(d)); ties broken by row order."""
    fused: dict[int, float] = {}
    for run in runs:
        for rank, (row, _) in enumerate(run[:depth], start=1):
            fused[row] = fused.get(row, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
