from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_session
from ..models import DismissedJob, Job, SavedJob, User
from ..schemas import DismissJobRequest, JobOut, MatchOut, SaveJobRequest, SearchResponse
from ..security import current_user
from ..services.embeddings import get_embedder
from ..services.ranking import score_job
from ..services.retrieval import RetrievedJob, SearchFilters
from ..services.search import dismissed_job_ids, get_or_create_profile, saved_job_ids, search_jobs
from .serializers import match_out

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(min_length=1, description="Natural-language search query"),
    remote: bool | None = None,
    min_salary: int | None = None,
    location: str | None = None,
    employment_type: str | None = None,
    posted_within_days: int | None = None,
    limit: int = Query(default=10, ge=1, le=50),
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> SearchResponse:
    filters = SearchFilters(
        remote=remote,
        min_salary=min_salary,
        location=location,
        employment_type=employment_type,
        posted_within_days=posted_within_days,
    )
    outcome = search_jobs(session, user, get_embedder(), q, filters=filters, limit=limit)
    return SearchResponse(
        query=q,
        count=len(outcome.results),
        results=[match_out(item, outcome.saved_ids, outcome.dismissed_ids) for item in outcome.results],
    )


@router.get("/saved", response_model=list[JobOut])
def list_saved(user: User = Depends(current_user), session: Session = Depends(get_session)) -> list[Job]:
    saved = session.scalars(
        select(Job).join(SavedJob, SavedJob.job_id == Job.id).where(SavedJob.user_id == user.id)
    ).all()
    # A saved job whose duplicate won the merge is shown as the winner, once.
    resolved: dict[uuid.UUID, Job] = {}
    for job in saved:
        target = session.get(Job, job.merged_into_id) if job.merged_into_id else job
        resolved[target.id] = target
    return list(resolved.values())


@router.get("/{job_id}", response_model=MatchOut)
def read_job(
    job_id: uuid.UUID,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> MatchOut:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    profile = get_or_create_profile(session, user)
    scored = score_job(profile, RetrievedJob(job=job))
    return match_out(scored, saved_job_ids(session, user), dismissed_job_ids(session, user))


@router.post("/{job_id}/save", status_code=status.HTTP_201_CREATED)
def save_job(
    job_id: uuid.UUID,
    payload: SaveJobRequest,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> dict:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    existing = session.scalar(
        select(SavedJob).where(SavedJob.user_id == user.id, SavedJob.job_id == job_id)
    )
    if existing is None:
        session.add(SavedJob(user_id=user.id, job_id=job_id, note=payload.note))
    else:
        existing.note = payload.note
    session.commit()
    return {"saved": str(job_id)}


@router.delete("/{job_id}/save", status_code=status.HTTP_204_NO_CONTENT)
def unsave_job(
    job_id: uuid.UUID,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> None:
    existing = session.scalar(
        select(SavedJob).where(SavedJob.user_id == user.id, SavedJob.job_id == job_id)
    )
    if existing is not None:
        session.delete(existing)
        session.commit()


@router.post("/{job_id}/dismiss", status_code=status.HTTP_201_CREATED)
def dismiss_job(
    job_id: uuid.UUID,
    payload: DismissJobRequest,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> dict:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    existing = session.scalar(
        select(DismissedJob).where(DismissedJob.user_id == user.id, DismissedJob.job_id == job_id)
    )
    if existing is None:
        session.add(DismissedJob(user_id=user.id, job_id=job_id, reason=payload.reason))
    else:
        existing.reason = payload.reason
    session.commit()
    return {"dismissed": str(job_id)}
