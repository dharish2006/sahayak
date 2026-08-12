"""Embeddings.

The prototype uses a hashing bag-of-words embedder: no model download, no API
call, deterministic, and good enough to prove the retrieval path end to end.

It sits behind `Embedder`, so moving to a real sentence-transformer or a hosted
embedding API means adding one class and changing one line in `get_embedder()`.
Nothing in the retrieval or generation layer knows the difference.
"""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod

from app.config import settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "was", "were",
    "for", "on", "with", "as", "by", "that", "this", "it", "be", "at", "from",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 2]


class Embedder(ABC):
    dim: int

    @abstractmethod
    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class HashingEmbedder(Embedder):
    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim or settings.embedding_dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize(text)
        if not tokens:
            return vec
        for token in tokens:
            # Two hashes per token: unigram plus a stemmed prefix, so
            # "photosynthesis" and "photosynthetic" partly overlap.
            for form, weight in ((token, 1.0), (token[:5], 0.5)):
                idx = hash_str(form) % self.dim
                sign = 1.0 if hash_str(form + "#") % 2 == 0 else -1.0
                vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def hash_str(s: str) -> int:
    """Stable across processes, unlike Python's randomised builtin hash()."""
    h = 2166136261
    for ch in s.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # both vectors are unit length


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = HashingEmbedder()
    return _embedder
