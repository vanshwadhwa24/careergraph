"""Embedding providers.

Three providers share one interface:

- "local" (default): BAAI/bge-small-en-v1.5 through fastembed, 384 dimensions,
  CPU only, model downloaded once.
- "hash": token feature hashing, deterministic and dependency-free. It captures
  lexical overlap rather than meaning, which is what the test suite uses so
  tests stay fast and offline.
- "openai": hosted embeddings. Changing the dimension means changing the
  embedding column with a migration.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from ..config import get_settings

TOKEN_RE = re.compile(r"[a-z0-9+#.]{2,}")

STOPWORDS = {
    "the", "and", "for", "with", "you", "our", "are", "will", "have", "this", "that",
    "from", "your", "who", "all", "can", "not", "but", "they", "their", "them", "was",
    "job", "role", "work", "team", "teams", "years", "year", "experience", "skills",
    "ability", "strong", "good", "great", "plus", "etc", "per", "use", "using", "used",
}


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class HashingEmbedder:
    """Deterministic feature hashing over word tokens and word bigrams."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = _tokens(text)
        if not tokens:
            return vector
        features: list[tuple[str, float]] = [(t, 1.0) for t in tokens]
        features += [(f"{a}_{b}", 0.5) for a, b in zip(tokens, tokens[1:])]
        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign * weight
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            return vector
        return [v / norm for v in vector]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class LocalEmbedder:
    """Sentence embeddings from a local ONNX model, via fastembed.

    BAAI/bge-small-en-v1.5 is 384 dimensions, which matches the embedding
    column, and runs on CPU. The model is downloaded on first use (about 90 MB)
    and then cached on disk.
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384):
        from fastembed import TextEmbedding  # heavy import, kept lazy

        self.model_name = model_name
        self.dim = dim
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [[float(value) for value in vector] for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [float(value) for value in next(iter(self._model.query_embed([text])))]


class OpenAIEmbedder:
    """Real embeddings from the OpenAI embeddings endpoint."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", base_url: str = "https://api.openai.com/v1", dim: int = 1536):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for EMBEDDING_PROVIDER=openai")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = httpx.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
            timeout=60.0,
        )
        response.raise_for_status()
        payload = response.json()
        return [item["embedding"] for item in sorted(payload["data"], key=lambda d: d["index"])]

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


_cached: dict[str, Embedder] = {}


def get_embedder() -> Embedder:
    settings = get_settings()
    provider = settings.embedding_provider.lower()
    if provider in _cached:
        return _cached[provider]
    if provider == "openai":
        embedder: Embedder = OpenAIEmbedder(
            settings.openai_api_key, base_url=settings.openai_base_url, dim=settings.embedding_dim
        )
    elif provider == "local":
        embedder = LocalEmbedder(model_name=settings.embedding_model, dim=settings.embedding_dim)
    elif provider == "hash":
        embedder = HashingEmbedder(settings.embedding_dim)
    else:
        raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider}")
    _cached[provider] = embedder
    return embedder
