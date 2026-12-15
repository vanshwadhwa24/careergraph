from __future__ import annotations

import json
import pathlib

import httpx
import pytest

from app.services.ingest import (
    fetch_remotive,
    normalize_remotive,
    parse_salary,
    run_ingest,
    upsert_jobs,
)

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "remotive_sample.json"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("$70k - $90k", (70000, 90000, "USD")),
        ("60,000 - 80,000 USD", (60000, 80000, "USD")),
        ("₹15,00,000", (1500000, 1500000, "INR")),
        ("€55.000", (55000, 55000, "EUR")),
        ("$14 - $20/hour", (None, None, "USD")),
        ("$35,3k- $52k", (None, None, "USD")),
        ("", (None, None, "")),
    ],
)
def test_parse_salary(text, expected):
    assert parse_salary(text) == expected


def test_normalize_remotive_maps_fields():
    payload = json.loads(FIXTURE.read_text())
    job = normalize_remotive(payload["jobs"][0])
    assert job.source == "remotive"
    assert job.external_id == str(payload["jobs"][0]["id"])
    assert job.title
    assert job.url.startswith("http")
    assert job.tags
    assert job.content_hash
    assert job.embedding_text()


def test_upsert_is_idempotent_and_updates_on_change(session, embedder):
    payload = json.loads(FIXTURE.read_text())
    jobs = [normalize_remotive(raw) for raw in payload["jobs"]]

    first = upsert_jobs(session, jobs, embedder)
    session.commit()
    assert (first.inserted, first.updated, first.skipped) == (len(jobs), 0, 0)

    second = upsert_jobs(session, jobs, embedder)
    session.commit()
    assert (second.inserted, second.updated, second.skipped) == (0, 0, len(jobs))

    changed = [normalize_remotive({**payload["jobs"][0], "title": "Renamed Role"})]
    third = upsert_jobs(session, changed, embedder)
    session.commit()
    assert third.updated == 1


def test_run_ingest_through_http_client(session, embedder):
    payload = json.loads(FIXTURE.read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        assert "remotive" in str(request.url)
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        stats = run_ingest(session, embedder, limit=2, client=client)
    session.commit()
    assert stats.fetched == len(payload["jobs"])
    assert stats.inserted == len(payload["jobs"])


@pytest.mark.network
def test_fetch_live_remotive():
    jobs = fetch_remotive(limit=3)
    assert jobs
    assert "title" in jobs[0]
