"""Recompute embeddings for every stored job: python -m scripts.reembed.

Use it after changing EMBEDDING_PROVIDER or EMBEDDING_MODEL. The embedding
column's dimension must match the model, so a different dimension also needs a
migration.
"""

from __future__ import annotations

from sqlalchemy import select

from app.db import session_scope
from app.models import Job
from app.services.embeddings import get_embedder

BATCH = 32


def main() -> None:
    embedder = get_embedder()
    with session_scope() as session:
        jobs = list(session.scalars(select(Job).order_by(Job.ingested_at)))
        for start in range(0, len(jobs), BATCH):
            chunk = jobs[start : start + BATCH]
            texts = [
                " ".join(
                    [job.title, job.company, job.category, " ".join(job.tags or []), (job.description or "")[:2000]]
                ).strip()
                for job in chunk
            ]
            for job, vector in zip(chunk, embedder.embed(texts)):
                job.embedding = vector
        print(f"re-embedded {len(jobs)} job(s) with {type(embedder).__name__}")


if __name__ == "__main__":
    main()
