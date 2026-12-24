"""Lifecycle: a job that leaves a feed is closed, not deleted.

Keeping the row means a saved job keeps pointing at something, an evaluation
set keeps its evidence, and "why did this vanish from my results" has an
answer with a date on it.

The transitions are driven only by full runs. A limited fetch (`--limit 20`)
says nothing about the postings it did not ask for, so it never closes
anything.

The mass-closure guard is the one thing standing between a broken source and
an empty corpus: if a run returns far fewer postings than the source usually
does, the run is treated as broken and no closures are applied. The guard is
deliberately biased towards showing a job that has closed over hiding one that
has not.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import median

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import IngestionRun, Job

logger = logging.getLogger("careergraph.lifecycle")

STALE_AFTER_MISSES = 2
CLOSE_AFTER_MISSES = 4

# The guard: a full run returning under this share of the source's usual count
# is treated as broken. Both numbers are documented in the README, because a
# guard nobody can explain is a guard nobody trusts.
GUARD_RATIO = 0.6
GUARD_MIN_BASELINE = 20
GUARD_RELEASE_AFTER = 2
BASELINE_WINDOW = 5

CLOSED_REASON = "absent from {misses} consecutive full runs of {source}"


@dataclass
class LifecycleOutcome:
    baseline: int | None = None
    current: int = 0
    guarded: bool = False
    guard_released: bool = False
    staled: int = 0
    closed: int = 0
    reopened: int = 0
    reason: str = ""


def baseline_for(session: Session, source: str, *, exclude_run_id=None) -> int | None:
    """The source's usual count: the median of its recent trustworthy runs.

    A median rather than the last count, so one odd run does not move the
    reference point, and guarded runs are excluded so a sustained drop does not
    ratchet the baseline down on its own.
    """
    statement = (
        select(IngestionRun.fetched)
        .where(
            IngestionRun.source == source,
            IngestionRun.full.is_(True),
            IngestionRun.status.in_(("ok", "guard_released")),
        )
        .order_by(IngestionRun.started_at.desc())
        .limit(BASELINE_WINDOW)
    )
    if exclude_run_id is not None:
        statement = statement.where(IngestionRun.id != exclude_run_id)
    counts = [count for count in session.scalars(statement).all() if count]
    if not counts:
        return None
    return int(median(counts))


def consecutive_guarded_runs(session: Session, source: str, *, exclude_run_id=None) -> int:
    statement = (
        select(IngestionRun.status)
        .where(IngestionRun.source == source, IngestionRun.full.is_(True))
        .order_by(IngestionRun.started_at.desc())
        .limit(GUARD_RELEASE_AFTER + 1)
    )
    if exclude_run_id is not None:
        statement = statement.where(IngestionRun.id != exclude_run_id)
    guarded = 0
    for status in session.scalars(statement).all():
        if status != "guarded":
            break
        guarded += 1
    return guarded


def apply_lifecycle(
    session: Session,
    source: str,
    seen_external_ids: set[str],
    *,
    now: datetime | None = None,
    full: bool = True,
    run: IngestionRun | None = None,
) -> LifecycleOutcome:
    """Advance the lifecycle of one source's jobs after an ingestion run."""
    now = now or datetime.now(timezone.utc)
    outcome = LifecycleOutcome(current=len(seen_external_ids))

    if not full:
        outcome.reason = "partial run: lifecycle transitions skipped"
        if run is not None:
            run.status = "partial"
        return outcome

    baseline = baseline_for(session, source, exclude_run_id=run.id if run else None)
    outcome.baseline = baseline
    prior_guards = consecutive_guarded_runs(session, source, exclude_run_id=run.id if run else None)

    guarded = (
        baseline is not None
        and baseline >= GUARD_MIN_BASELINE
        and outcome.current < GUARD_RATIO * baseline
    )

    if guarded and prior_guards < GUARD_RELEASE_AFTER:
        outcome.guarded = True
        outcome.reason = (
            f"guard: {outcome.current} postings is under {GUARD_RATIO:.0%} of the {baseline} baseline; "
            "closures skipped this run"
        )
        logger.warning("lifecycle guard tripped for %s: %s", source, outcome.reason)
        if run is not None:
            run.status = "guarded"
            run.baseline = baseline
        return outcome

    if guarded:
        outcome.guard_released = True
        outcome.reason = (
            f"guard released after {prior_guards + 1} consecutive short runs; "
            f"adopting {outcome.current} as the new level for {source}"
        )
        logger.warning("lifecycle guard released for %s: %s", source, outcome.reason)

    jobs = session.scalars(
        select(Job).where(Job.source == source, Job.merged_into_id.is_(None))
    ).all()

    for job in jobs:
        if job.external_id in seen_external_ids:
            job.missed_runs = 0
            if job.status != "active":
                # It came back: a closed posting is live again, with the date
                # it reappeared recorded rather than overwritten.
                job.status = "active"
                job.reposted_at = now
                outcome.reopened += 1
            continue

        job.missed_runs = (job.missed_runs or 0) + 1
        if job.missed_runs >= CLOSE_AFTER_MISSES and job.status != "closed":
            job.status = "closed"
            job.closed_at = now
            job.closed_reason = CLOSED_REASON.format(misses=job.missed_runs, source=source)
            outcome.closed += 1
        elif job.missed_runs >= STALE_AFTER_MISSES and job.status == "active":
            job.status = "stale"
            outcome.staled += 1

    if run is not None:
        run.status = "guard_released" if outcome.guard_released else "ok"
        run.baseline = baseline
        run.staled = outcome.staled
        run.closed = outcome.closed

    return outcome
