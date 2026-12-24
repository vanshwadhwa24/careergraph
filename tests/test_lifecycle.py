from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from app.models import IngestionRun, Job
from app.services.dedupe import merge_jobs
from app.services.lifecycle import (
    CLOSE_AFTER_MISSES,
    GUARD_MIN_BASELINE,
    STALE_AFTER_MISSES,
    apply_lifecycle,
    baseline_for,
)

NOW = datetime(2026, 12, 24, 9, 0, tzinfo=timezone.utc)


def seed_runs(session, counts, *, source="remotive", status="ok"):
    for index, count in enumerate(counts):
        session.add(
            IngestionRun(
                source=source,
                full=True,
                status=status,
                fetched=count,
                started_at=NOW - timedelta(days=len(counts) - index),
            )
        )
    session.commit()


def test_a_partial_run_never_closes_anything(session, make_job):
    job = make_job(source="remotive", external_id="p1", title="Engineer", company="Acme", description="x")
    job.missed_runs = CLOSE_AFTER_MISSES
    session.commit()

    outcome = apply_lifecycle(session, "remotive", set(), now=NOW, full=False)
    session.commit()
    session.refresh(job)

    assert outcome.reason.startswith("partial run")
    assert job.status == "active"


def test_misses_go_stale_then_closed_with_a_reason(session, make_job):
    job = make_job(source="remotive", external_id="s1", title="Engineer", company="Acme", description="x")

    for run in range(STALE_AFTER_MISSES):
        apply_lifecycle(session, "remotive", set(), now=NOW + timedelta(days=run))
    session.commit()
    session.refresh(job)
    assert job.status == "stale"
    assert job.missed_runs == STALE_AFTER_MISSES

    for run in range(STALE_AFTER_MISSES, CLOSE_AFTER_MISSES):
        apply_lifecycle(session, "remotive", set(), now=NOW + timedelta(days=run))
    session.commit()
    session.refresh(job)

    assert job.status == "closed"
    assert job.closed_at is not None
    assert "4 consecutive full runs of remotive" in job.closed_reason


def test_a_job_that_comes_back_is_active_again(session, make_job):
    job = make_job(source="remotive", external_id="r1", title="Engineer", company="Acme", description="x")
    job.status = "closed"
    job.closed_at = NOW
    job.missed_runs = CLOSE_AFTER_MISSES
    session.commit()

    outcome = apply_lifecycle(session, "remotive", {"r1"}, now=NOW + timedelta(days=1))
    session.commit()
    session.refresh(job)

    assert job.status == "active"
    assert job.reposted_at == NOW + timedelta(days=1)
    assert job.missed_runs == 0
    assert outcome.reopened == 1


def test_the_guard_skips_closures_when_a_run_comes_back_short(session, make_job):
    seed_runs(session, [100] * 5)
    job = make_job(source="remotive", external_id="g1", title="Engineer", company="Acme", description="x")
    job.missed_runs = CLOSE_AFTER_MISSES - 1
    session.commit()

    assert baseline_for(session, "remotive") == 100

    outcome = apply_lifecycle(session, "remotive", {f"x{index}" for index in range(30)}, now=NOW, full=True)
    session.commit()
    session.refresh(job)

    assert outcome.guarded is True
    assert outcome.closed == 0
    assert job.status == "active"
    assert "guard" in outcome.reason


def test_the_guard_is_released_after_two_short_runs(session, make_job):
    """A drop that persists is real: the guard must not freeze the corpus forever."""
    seed_runs(session, [100] * 5)
    for _ in range(2):
        session.add(
            IngestionRun(source="remotive", full=True, status="guarded", fetched=30, started_at=NOW)
        )
    session.commit()

    job = make_job(source="remotive", external_id="g2", title="Engineer", company="Acme", description="x")
    job.missed_runs = CLOSE_AFTER_MISSES - 1
    session.commit()

    outcome = apply_lifecycle(session, "remotive", {f"x{index}" for index in range(30)}, now=NOW, full=True)
    session.commit()
    session.refresh(job)

    assert outcome.guard_released is True
    assert job.status == "closed"


def test_a_tiny_source_is_not_guarded_on_noise(session, make_job):
    seed_runs(session, [5] * 5)  # under GUARD_MIN_BASELINE
    job = make_job(source="remotive", external_id="t1", title="Engineer", company="Acme", description="x")
    job.missed_runs = CLOSE_AFTER_MISSES - 1
    session.commit()

    outcome = apply_lifecycle(session, "remotive", {"other"}, now=NOW, full=True)
    session.commit()
    session.refresh(job)

    assert GUARD_MIN_BASELINE > 5
    assert outcome.guarded is False
    assert job.status == "closed"


def test_a_merged_loser_is_left_alone(session, make_job):
    loser = make_job(source="remotive", external_id="m1", title="Engineer", company="Acme", description="x")
    winner = make_job(source="greenhouse", external_id="m2", title="Engineer", company="Acme", description="y")
    merge_jobs(session, loser=loser, winner=winner, method="manual", score=1.0, actor="test")
    session.commit()

    for run in range(CLOSE_AFTER_MISSES):
        apply_lifecycle(session, "remotive", set(), now=NOW + timedelta(days=run))
    session.commit()
    session.refresh(loser)

    assert loser.missed_runs == 0
    assert loser.status == "active"
