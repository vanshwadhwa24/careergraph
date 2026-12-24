"""Hybrid retrieval: Postgres full-text search fused with pgvector similarity.

Two independent candidate lists are produced, each ranked, then fused with
reciprocal rank fusion (RRF). RRF is used instead of adding the raw scores
because ts_rank_cd and cosine distance live on different scales, and rank
fusion needs no tuning per query.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Job
from .embeddings import Embedder


@dataclass(frozen=True)
class SearchFilters:
    remote: bool | None = None
    min_salary: int | None = None
    location: str | None = None
    employment_type: str | None = None
    posted_within_days: int | None = None
    exclude_ids: frozenset[uuid.UUID] = frozenset()


@dataclass
class RetrievedJob:
    job: Job
    keyword_score: float = 0.0
    vector_distance: float | None = None
    fused_score: float = 0.0


def _apply_filters(stmt: Select, filters: SearchFilters) -> Select:
    # A closed job is history and a merged job is a duplicate: neither is a
    # candidate, whatever the caller asked for.
    stmt = stmt.where(Job.status == "active", Job.merged_into_id.is_(None))
    if filters.remote is not None:
        stmt = stmt.where(Job.remote.is_(filters.remote))
    if filters.min_salary is not None:
        stmt = stmt.where(or_(Job.salary_max >= filters.min_salary, Job.salary_max.is_(None)))
    if filters.location:
        wanted = filters.location.lower()
        stmt = stmt.where(
            or_(
                func.lower(Job.location).contains(wanted),
                func.lower(func.array_to_string(Job.locations, " ")).contains(wanted),
            )
        )
    if filters.employment_type:
        stmt = stmt.where(func.lower(Job.employment_type).contains(filters.employment_type.lower()))
    if filters.posted_within_days is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=filters.posted_within_days)
        stmt = stmt.where(or_(Job.posted_at >= cutoff, Job.posted_at.is_(None)))
    if filters.exclude_ids:
        stmt = stmt.where(Job.id.notin_(filters.exclude_ids))
    return stmt


class HybridRetriever:
    def __init__(
        self,
        session: Session,
        embedder: Embedder,
        *,
        candidates: int | None = None,
        rrf_k: int | None = None,
    ):
        settings = get_settings()
        self.session = session
        self.embedder = embedder
        self.candidates = candidates or settings.retrieval_candidates
        self.rrf_k = rrf_k or settings.rrf_k

    # --- candidate lists -------------------------------------------------
    def _keyword_candidates(self, query: str, filters: SearchFilters) -> list[tuple[Job, float]]:
        tsquery = func.websearch_to_tsquery("english", query)
        stmt = select(Job, func.ts_rank_cd(Job.search_tsv, tsquery).label("rank")).where(
            Job.search_tsv.op("@@")(tsquery)
        )
        stmt = _apply_filters(stmt, filters).order_by(func.ts_rank_cd(Job.search_tsv, tsquery).desc())
        rows = self.session.execute(stmt.limit(self.candidates)).all()
        if rows:
            return [(job, float(rank)) for job, rank in rows]

        # websearch_to_tsquery ANDs terms, which is too strict for a chat-style
        # query. Fall back to OR over the same terms before giving up.
        terms = [t for t in query.replace('"', " ").split() if t.strip()]
        if not terms:
            return []
        or_query = func.to_tsquery("english", " | ".join(terms))
        stmt = select(Job, func.ts_rank_cd(Job.search_tsv, or_query).label("rank")).where(
            Job.search_tsv.op("@@")(or_query)
        )
        stmt = _apply_filters(stmt, filters).order_by(func.ts_rank_cd(Job.search_tsv, or_query).desc())
        rows = self.session.execute(stmt.limit(self.candidates)).all()
        return [(job, float(rank)) for job, rank in rows]

    def _vector_candidates(self, query: str, filters: SearchFilters) -> list[tuple[Job, float]]:
        vector = self.embedder.embed_query(query)
        distance = Job.embedding.cosine_distance(vector).label("distance")
        stmt = select(Job, distance).where(Job.embedding.is_not(None))
        stmt = _apply_filters(stmt, filters).order_by(distance)
        rows = self.session.execute(stmt.limit(self.candidates)).all()
        return [(job, float(dist)) for job, dist in rows]

    # Public names for the two arms: the evaluation harness compares them
    # against the fused ranking, so they cannot be private.
    def keyword_candidates(self, query: str, filters: SearchFilters | None = None):
        return self._keyword_candidates(query, filters or SearchFilters())

    def vector_candidates(self, query: str, filters: SearchFilters | None = None):
        return self._vector_candidates(query, filters or SearchFilters())

    # --- fusion ----------------------------------------------------------
    def search(self, query: str, filters: SearchFilters | None = None, limit: int = 20) -> list[RetrievedJob]:
        query = (query or "").strip()
        filters = filters or SearchFilters()
        if not query:
            return []

        keyword = self._keyword_candidates(query, filters)
        vector = self._vector_candidates(query, filters)

        by_id: dict[uuid.UUID, RetrievedJob] = {}
        max_rank = max((rank for _, rank in keyword), default=0.0) or 1.0
        for position, (job, rank) in enumerate(keyword, start=1):
            item = by_id.setdefault(job.id, RetrievedJob(job=job))
            item.keyword_score = rank / max_rank
            item.fused_score += 1.0 / (self.rrf_k + position)
        for position, (job, dist) in enumerate(vector, start=1):
            item = by_id.setdefault(job.id, RetrievedJob(job=job))
            item.vector_distance = dist
            item.fused_score += 1.0 / (self.rrf_k + position)

        ranked = sorted(by_id.values(), key=lambda item: item.fused_score, reverse=True)
        return ranked[:limit]


def semantic_similarity(distance: float | None) -> float:
    if distance is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - distance))
