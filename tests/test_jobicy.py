from __future__ import annotations

import json
import pathlib

import httpx
import pytest
from sqlalchemy import func, select

from app.models import IngestionRun, Job
from app.services.dedupe import find_candidates
from app.services.ingest import (
    NormalizedJob,
    normalize_jobicy,
    run_ingest,
    upsert_jobs,
)

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "jobicy_sample.json"


def test_normalize_jobicy_maps_the_canonical_fields():
    payload = json.loads(FIXTURE.read_text())
    raw = payload["jobs"][0]
    job = normalize_jobicy(raw)

    assert job.source == "jobicy"
    assert job.external_id == str(raw["id"])
    assert job.title == raw["jobTitle"]
    assert job.company == raw["companyName"]
    assert job.remote is True
    assert job.url.startswith("http")
    assert job.tags
    assert job.content_hash
    assert job.posted_at is not None
    assert job.employment_type


def test_hourly_pay_is_not_treated_as_an_annual_salary():
    payload = json.loads(FIXTURE.read_text())
    raw = dict(payload["jobs"][0])
    raw["salaryPeriod"] = "hourly"
    raw["salaryMin"] = "45"
    raw["salaryMax"] = "60"
    job = normalize_jobicy(raw)
    assert (job.salary_min, job.salary_max) == (None, None)


def test_run_ingest_for_the_second_source_records_its_own_run(session, embedder):
    payload = json.loads(FIXTURE.read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        assert "jobicy" in str(request.url)
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        stats = run_ingest(session, embedder, limit=5, client=client, source="jobicy")
    session.commit()

    assert stats.inserted == len(payload["jobs"])
    run = session.get(IngestionRun, stats.run_id)
    assert run.source == "jobicy"
    assert run.fetched == len(payload["jobs"])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        again = run_ingest(session, embedder, limit=5, client=client, source="jobicy")
    session.commit()
    assert again.inserted == 0
    assert session.scalar(select(func.count()).select_from(Job)) == len(payload["jobs"])


def test_an_unknown_source_is_rejected(session, embedder):
    with pytest.raises(ValueError):
        run_ingest(session, embedder, source="nope")


def test_the_same_posting_from_two_sources_becomes_one_candidate(session, embedder):
    """The point of the second source: a real cross-source duplicate pair."""
    remotive_side = NormalizedJob(
        source="remotive",
        external_id="r-1",
        title="Senior Backend Engineer",
        company="Acme, Inc.",
        location="Worldwide",
        remote=True,
        employment_type="full-time",
        category="Software Development",
        salary_min=None,
        salary_max=None,
        salary_currency="",
        description="Own our Python services on Postgres and the public API that customers build against.",
        tags=["python", "postgres"],
        url="https://remotive.com/jobs/1",
        posted_at=None,
        content_hash="r-hash",
    )
    jobicy_side = NormalizedJob(
        source="jobicy",
        external_id="j-1",
        title="Senior Backend Engineer (Python)",
        company="Acme Inc",
        location="USA",
        remote=True,
        employment_type="full-time",
        category="Software Development",
        salary_min=90000,
        salary_max=120000,
        salary_currency="USD",
        description="Own our Python services on Postgres and the public API that customers build against.",
        tags=["python", "postgres"],
        url="https://jobicy.com/jobs/1",
        posted_at=None,
        content_hash="j-hash",
    )

    upsert_jobs(session, [remotive_side, jobicy_side], embedder)
    session.commit()

    candidates = find_candidates(session)
    pair = [
        candidate
        for candidate in candidates
        if {candidate.loser.source, candidate.winner.source} == {"remotive", "jobicy"}
    ]
    assert len(pair) == 1
    candidate = pair[0]
    assert candidate.method == "trigram"
    assert candidate.seniority_mismatch is False
    assert candidate.score >= 0.72
    # The richer record wins: the one with a published salary.
    assert candidate.winner.source == "jobicy"
