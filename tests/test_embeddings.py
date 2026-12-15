from __future__ import annotations

import pytest

from app.services.embeddings import HashingEmbedder


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(64)
    first = embedder.embed(["python backend engineer"])[0]
    second = embedder.embed(["python backend engineer"])[0]
    assert first == second
    assert len(first) == 64
    assert abs(sum(value * value for value in first) - 1.0) < 1e-6
    assert embedder.embed_query("python backend engineer") == first


def test_local_embedder_puts_related_text_closer():
    pytest.importorskip("fastembed", reason="local embedding model not installed")
    from app.services.embeddings import LocalEmbedder

    embedder = LocalEmbedder()
    query = embedder.embed_query("python backend engineer with sql")
    assert len(query) == 384

    vectors = embedder.embed(
        [
            "Senior Python Backend Engineer, FastAPI, PostgreSQL",
            "Customer service representative taking phone calls",
        ]
    )
    backend, support = vectors

    def cosine(a, b):
        return sum(x * y for x, y in zip(a, b))

    assert cosine(query, backend) > cosine(query, support)
