# ============================================================
# tools/embeddings.py — Local embedding wrapper with caching
#
# Uses sentence-transformers (runs 100% locally, no API cost).
# Embeddings are cached in a dict to avoid recomputing them
# for the same text across the session.
# ============================================================

import hashlib
import logging
from typing import List, Union

import numpy as np
from sentence_transformers import SentenceTransformer

from config import settings

logger = logging.getLogger(__name__)

# ── Model singleton ─────────────────────────────────────────
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model once."""
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _model = SentenceTransformer(settings.embedding_model)
    return _model


# ── In-memory cache: text hash → embedding ──────────────────
_cache: dict[str, np.ndarray] = {}


def _cache_key(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


# ── Public API ───────────────────────────────────────────────

def embed_text(text: str) -> List[float]:
    """
    Return embedding for a single text string.
    Result is cached by MD5 hash of the text.
    """
    key = _cache_key(text)
    if key in _cache:
        return _cache[key].tolist()

    model = _get_model()
    vec = model.encode(text, normalize_embeddings=True)
    _cache[key] = vec
    return vec.tolist()


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Batch embed multiple texts efficiently.
    Already-cached texts are served from cache; rest are batched.
    """
    keys = [_cache_key(t) for t in texts]
    results: list = [None] * len(texts)

    # Separate cached vs uncached
    uncached_indices = []
    for i, (k, _) in enumerate(zip(keys, texts)):
        if k in _cache:
            results[i] = _cache[k].tolist()
        else:
            uncached_indices.append(i)

    if uncached_indices:
        model = _get_model()
        batch = [texts[i] for i in uncached_indices]
        vecs = model.encode(batch, normalize_embeddings=True, batch_size=32)
        for j, i in enumerate(uncached_indices):
            _cache[keys[i]] = vecs[j]
            results[i] = vecs[j].tolist()

    return results


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Cosine similarity between two L2-normalised embedding vectors."""
    a = np.array(vec_a)
    b = np.array(vec_b)
    # Both vectors are already normalised (normalize_embeddings=True),
    # so dot product == cosine similarity.
    return float(np.dot(a, b))


def top_k_similar(query: str, corpus: List[str], k: int = 5) -> List[tuple[str, float]]:
    """
    Return the top-k most similar strings from corpus to query.

    Returns:
        List of (text, similarity_score) tuples, sorted descending.
    """
    if not corpus:
        return []
    query_vec = embed_text(query)
    corpus_vecs = embed_texts(corpus)
    scored = [(text, cosine_similarity(query_vec, vec)) for text, vec in zip(corpus, corpus_vecs)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]