from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_session, session_scope
from ..models import IngestionRun, Job, JobDuplicate
from ..schemas import (
    DedupeCandidateOut,
    DedupeReport,
    DedupeRequest,
    DuplicateOut,
    IngestRequest,
    MergeOut,
    MergeRequest,
    RunOut,
)
from ..security import require_admin
from ..services.dedupe import DuplicateError, duplicate_rate, duplicates_for, find_candidates, merge_jobs, unmerge
from ..services.embeddings import get_embedder
from ..services.ingest import run_ingest

router = APIRouter(prefix="/admin", tags=["admin"])

ACTOR = "admin-token"


def _ingest_in_background(limit: int, full: bool) -> None:
    with session_scope() as session:
        run_ingest(session, get_embedder(), limit=limit, full=full)


@router.post(
    "/ingest",
    response_model=None,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_admin)],
)
def ingest(
    payload: IngestRequest,
    background_tasks: BackgroundTasks,
    background: bool = True,
    session: Session = Depends(get_session),
):
    if background:
        background_tasks.add_task(_ingest_in_background, payload.limit, payload.full)
        return {"status": "queued"}
    stats = run_ingest(session, get_embedder(), limit=payload.limit, full=payload.full)
    session.commit()
    return {
        "status": "done",
        "fetched": stats.fetched,
        "inserted": stats.inserted,
        "updated": stats.updated,
        "skipped": stats.skipped,
        "reopened": stats.reopened,
        "run_id": str(stats.run_id) if stats.run_id else None,
        "lifecycle": {
            "baseline": stats.lifecycle.baseline if stats.lifecycle else None,
            "guarded": stats.lifecycle.guarded if stats.lifecycle else False,
            "staled": stats.lifecycle.staled if stats.lifecycle else 0,
            "closed": stats.lifecycle.closed if stats.lifecycle else 0,
            "reason": stats.lifecycle.reason if stats.lifecycle else "",
        },
    }


def _candidate_out(candidate) -> DedupeCandidateOut:
    return DedupeCandidateOut(
        loser_id=candidate.loser.id,
        winner_id=candidate.winner.id,
        method=candidate.method,
        score=round(candidate.score, 4),
        title_similarity=candidate.title_similarity,
        description_similarity=candidate.description_similarity,
        seniority_mismatch=candidate.seniority_mismatch,
        reason=candidate.reason,
        loser_title=candidate.loser.title,
        loser_company=candidate.loser.company,
        loser_source=candidate.loser.source,
        winner_title=candidate.winner.title,
        winner_company=candidate.winner.company,
        winner_source=candidate.winner.source,
    )


@router.post("/dedupe", response_model=DedupeReport, dependencies=[Depends(require_admin)])
def dedupe(payload: DedupeRequest, session: Session = Depends(get_session)) -> DedupeReport:
    """Find cross-source duplicates. A dry run unless `dry_run` is false.

    Only pairs above the apply threshold whose seniority markers agree are
    merged; everything else is reported for a human to look at.
    """
    candidates = find_candidates(
        session, title_threshold=payload.title_threshold, limit=payload.limit
    )
    applied: list[MergeOut] = []
    if not payload.dry_run:
        for candidate in candidates:
            if candidate.seniority_mismatch or candidate.score < payload.apply_threshold:
                continue
            try:
                duplicate = merge_jobs(
                    session,
                    loser=candidate.loser,
                    winner=candidate.winner,
                    method=candidate.method,
                    score=candidate.score,
                    actor=ACTOR,
                    reason=candidate.reason,
                )
            except DuplicateError:
                continue
            applied.append(
                MergeOut(
                    duplicate_id=duplicate.id,
                    loser_job_id=duplicate.loser_job_id,
                    winner_job_id=duplicate.winner_job_id,
                )
            )
        session.commit()

    return DedupeReport(
        dry_run=payload.dry_run,
        candidates=[_candidate_out(candidate) for candidate in candidates],
        applied=applied,
        corpus=duplicate_rate(session),
    )


@router.get(
    "/jobs/{job_id}/duplicates",
    response_model=list[DuplicateOut],
    dependencies=[Depends(require_admin)],
)
def job_duplicates(job_id: uuid.UUID, session: Session = Depends(get_session)) -> list[JobDuplicate]:
    return duplicates_for(session, job_id)


@router.post(
    "/jobs/{job_id}/merge",
    response_model=MergeOut,
    dependencies=[Depends(require_admin)],
)
def merge(
    job_id: uuid.UUID,
    payload: MergeRequest,
    session: Session = Depends(get_session),
) -> MergeOut:
    loser = session.get(Job, job_id)
    winner = session.get(Job, payload.into)
    if loser is None or winner is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    try:
        duplicate = merge_jobs(
            session,
            loser=loser,
            winner=winner,
            method="manual",
            score=1.0,
            actor=ACTOR,
            reason=payload.reason or "manual merge",
        )
    except DuplicateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    session.commit()
    return MergeOut(
        duplicate_id=duplicate.id,
        loser_job_id=duplicate.loser_job_id,
        winner_job_id=duplicate.winner_job_id,
    )


@router.post(
    "/jobs/{job_id}/unmerge",
    response_model=DuplicateOut,
    dependencies=[Depends(require_admin)],
)
def revert_merge(job_id: uuid.UUID, session: Session = Depends(get_session)) -> JobDuplicate:
    duplicate = session.scalar(
        select(JobDuplicate).where(
            JobDuplicate.loser_job_id == job_id, JobDuplicate.reverted_at.is_(None)
        )
    )
    if duplicate is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No active merge for this job")
    try:
        unmerge(session, duplicate)
    except DuplicateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    session.commit()
    session.refresh(duplicate)
    return duplicate


@router.get("/runs", response_model=list[RunOut], dependencies=[Depends(require_admin)])
def runs(
    source: str | None = None,
    limit: int = Query(default=20, ge=1, le=200),
    session: Session = Depends(get_session),
) -> list[IngestionRun]:
    statement = select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(limit)
    if source:
        statement = statement.where(IngestionRun.source == source)
    return list(session.scalars(statement).all())
