from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_session
from ..models import DismissedJob, Job, JobEvent, SavedJob, User
from ..schemas import (
    DismissJobRequest,
    EventOut,
    EventRequest,
    JobOut,
    MatchOut,
    SaveJobRequest,
    SearchResponse,
)
from ..security import current_user, rate_limit
from ..services.embeddings import get_embedder
from ..services.ranking import score_job
from ..services.retrieval import RetrievedJob, SearchFilters
from ..services.search import dismissed_job_ids, get_or_create_profile, saved_job_ids, search_jobs
from .serializers import match_out

router = APIRouter(prefix="/jobs", tags=["jobs"], dependencies=[Depends(rate_limit)])

MAX_COMPARE = 4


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


@router.get("/compare", response_model=list[MatchOut])
def compare_jobs(
    ids: str = Query(description="Two to four job ids, comma separated"),
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> list[MatchOut]:
    """Compare up to four postings side by side, in the order asked for."""
    wanted: list[uuid.UUID] = []
    for raw in ids.split(","):
        raw = raw.strip()
        if not raw:
            continue
        try:
            job_id = uuid.UUID(raw)
        except ValueError:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Not a job id: {raw}")
        if job_id not in wanted:
            wanted.append(job_id)

    if not 2 <= len(wanted) <= MAX_COMPARE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Compare takes between 2 and {MAX_COMPARE} distinct job ids, got {len(wanted)}",
        )

    jobs = {job.id: job for job in session.scalars(select(Job).where(Job.id.in_(wanted))).all()}
    missing = [str(job_id) for job_id in wanted if job_id not in jobs]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Job not found: {', '.join(missing)}"
        )

    profile = get_or_create_profile(session, user)
    saved_ids, dismissed_ids = saved_job_ids(session, user), dismissed_job_ids(session, user)
    return [
        match_out(score_job(profile, RetrievedJob(job=jobs[job_id])), saved_ids, dismissed_ids)
        for job_id in wanted
    ]


@router.post("/{job_id}/events", response_model=EventOut, status_code=status.HTTP_201_CREATED)
def record_event(
    job_id: uuid.UUID,
    payload: EventRequest,
    request: Request,
    user: User = Depends(current_user),
    session: Session = Depends(get_session),
) -> EventOut:
    """Record what a user did with a result, once per idempotency key.

    A retried request with the same key returns the original event with
    `duplicate: true` instead of counting it twice, which is what makes a
    client safe to retry an impression or a click.
    """
    if session.get(Job, job_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")

    if payload.idempotency_key:
        existing = session.scalar(
            select(JobEvent).where(
                JobEvent.user_id == user.id, JobEvent.idempotency_key == payload.idempotency_key
            )
        )
        if existing is not None:
            return EventOut(
                id=existing.id,
                job_id=existing.job_id,
                kind=existing.kind,
                duplicate=True,
                created_at=existing.created_at,
            )

    event = JobEvent(
        user_id=user.id,
        job_id=job_id,
        kind=payload.kind,
        idempotency_key=payload.idempotency_key,
        request_id=getattr(request.state, "request_id", None),
    )
    session.add(event)
    session.commit()
    session.refresh(event)
    return EventOut(id=event.id, job_id=event.job_id, kind=event.kind, created_at=event.created_at)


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
