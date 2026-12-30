"""Pluggable embedding providers (local deterministic hash-vector + optional OpenAI)."""

from __future__ import annotations

import hashlib
import os
import re
from abc import ABC, abstractmethod

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "for", "with", "at", "by", "from", "as", "and", "or", "that", "this",
    "what", "when", "where", "how", "which", "who", "do", "does", "did", "must",
    "should", "can", "it", "its", "their", "before", "after", "any", "into",
}


class Embedder(ABC):
    dim: int

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


def _simple_stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


class LocalHashEmbedder(Embedder):
    """Lightweight L2-normalized feature-hashing embedder (zero downloads/API keys).

    Combines stemmed unigrams, bigrams, and character 4-grams into a fixed-dimension
    vector suitable for cosine similarity search in Qdrant.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _hash_feature(self, feat: str, weight: float, vec: np.ndarray) -> None:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(h, "little")
        idx = val % self.dim
        sign = 1.0 if (val >> 63) == 0 else -1.0
        vec[idx] += sign * weight

    def _encode_one(self, text: str) -> list[float]:
        tokens = [_simple_stem(t) for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]
        vec = np.zeros(self.dim, dtype=np.float32)

        for tok in tokens:
            self._hash_feature(f"w:{tok}", 2.0, vec)
            if len(tok) >= 4:
                for i in range(len(tok) - 3):
                    self._hash_feature(f"c:{tok[i:i+4]}", 0.35, vec)

        for i in range(len(tokens) - 1):
            self._hash_feature(f"b:{tokens[i]}_{tokens[i+1]}", 1.5, vec)

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]


class OpenAIEmbedder(Embedder):
    """Optional OpenAI embedding provider (requires `openai` package and OPENAI_API_KEY)."""

    def __init__(self, model: str = "text-embedding-3-small", dim: int = 1536) -> None:
        from openai import OpenAI  # type: ignore

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set when EMBED_PROVIDER=openai.")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in resp.data]


def build_embedder(provider: str, dim: int = 384, openai_model: str = "text-embedding-3-small") -> Embedder:
    if provider == "openai":
        return OpenAIEmbedder(model=openai_model, dim=1536)
    return LocalHashEmbedder(dim=dim)
