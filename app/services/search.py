"""The search pipeline shared by the REST API and the conversational agent."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import DismissedJob, Job, Profile, SavedJob, User
from .embeddings import Embedder
from .ranking import ScoredJob, score_job
from .retrieval import HybridRetriever, SearchFilters


def get_or_create_profile(session: Session, user: User) -> Profile:
    profile = session.scalar(select(Profile).where(Profile.user_id == user.id))
    if profile is None:
        profile = Profile(user_id=user.id, target_roles=[], skills=[], locations=[])
        session.add(profile)
        session.flush()
    return profile


@dataclass
class SearchOutcome:
    results: list[ScoredJob] = field(default_factory=list)
    saved_ids: set[uuid.UUID] = field(default_factory=set)
    dismissed_ids: set[uuid.UUID] = field(default_factory=set)


def _with_merged_targets(session: Session, ids: set[uuid.UUID]) -> set[uuid.UUID]:
    """Add the jobs that these ids were merged into.

    A merge must not resurrect a job the user already dismissed, and a saved
    job must keep showing up after its duplicate became the canonical row.
    """
    if not ids:
        return set()
    targets = session.scalars(
        select(Job.merged_into_id).where(Job.id.in_(ids), Job.merged_into_id.isnot(None))
    ).all()
    return set(ids) | {target for target in targets if target is not None}


def dismissed_job_ids(session: Session, user: User) -> set[uuid.UUID]:
    ids = set(
        session.scalars(select(DismissedJob.job_id).where(DismissedJob.user_id == user.id)).all()
    )
    return _with_merged_targets(session, ids)


def saved_job_ids(session: Session, user: User) -> set[uuid.UUID]:
    ids = set(session.scalars(select(SavedJob.job_id).where(SavedJob.user_id == user.id)).all())
    return _with_merged_targets(session, ids)


def search_jobs(
    session: Session,
    user: User,
    embedder: Embedder,
    query: str,
    filters: SearchFilters | None = None,
    limit: int = 10,
    include_dismissed: bool = False,
    order: str = "rrf",
) -> SearchOutcome:
    profile = get_or_create_profile(session, user)
    filters = filters or SearchFilters()
    dismissed = dismissed_job_ids(session, user)
    if not include_dismissed:
        filters = SearchFilters(
            remote=filters.remote,
            min_salary=filters.min_salary,
            location=filters.location,
            employment_type=filters.employment_type,
            posted_within_days=filters.posted_within_days,
            exclude_ids=filters.exclude_ids | frozenset(dismissed),
        )

    retriever = HybridRetriever(session, embedder)
    retrieved = retriever.search(query, filters=filters, limit=max(limit * 3, limit))
    scored = [score_job(profile, item) for item in retrieved]
    # Measured on 30 judged queries: the six-factor score orders worse than
    # reciprocal rank fusion (NDCG@10 0.810 against 0.878). So the fused order
    # is the default and the factors ride along as the explanation. `order`
    # exists so the losing variant stays runnable and comparable.
    if order == "score":
        scored.sort(key=lambda item: item.score, reverse=True)

    return SearchOutcome(
        results=scored[:limit],
        saved_ids=saved_job_ids(session, user),
        dismissed_ids=dismissed,
    )


def get_job(session: Session, job_id: uuid.UUID) -> Job | None:
    return session.get(Job, job_id)
