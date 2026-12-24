from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.config import get_settings
from app.models import IngestionRun, Job


@pytest.fixture()
def admin_headers(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "test-admin")
    get_settings.cache_clear()
    yield {"X-Admin-Token": "test-admin"}
    get_settings.cache_clear()


def test_admin_endpoints_require_the_admin_token(client, make_job, admin_headers):
    make_job(source="a", external_id="1", title="Engineer", company="Acme", description="x")
    assert client.post("/admin/dedupe", json={"dry_run": True}).status_code == 401
    response = client.post("/admin/dedupe", json={"dry_run": True}, headers={"X-Admin-Token": "wrong"})
    assert response.status_code == 401


def test_admin_endpoints_hide_themselves_without_a_configured_token(client, make_job):
    make_job(source="a", external_id="1", title="Engineer", company="Acme", description="x")
    assert client.post("/admin/dedupe", json={"dry_run": True}).status_code == 404


def test_dedupe_dry_run_reports_pairs_without_merging(client, session, make_job, admin_headers):
    left = make_job(
        source="remotive",
        external_id="a1",
        title="Senior Backend Engineer",
        company="Acme, Inc.",
        description="Build Python services on Postgres and own the public API.",
    )
    right = make_job(
        source="greenhouse",
        external_id="b1",
        title="Senior Backend Engineer (Python)",
        company="Acme Inc",
        description="Own Python services on Postgres and the public API for our team.",
    )

    response = client.post("/admin/dedupe", json={"dry_run": True}, headers=admin_headers)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["dry_run"] is True
    assert body["applied"] == []
    assert any(
        {candidate["loser_id"], candidate["winner_id"]} == {str(left.id), str(right.id)}
        for candidate in body["candidates"]
    )
    assert session.get(Job, left.id).merged_into_id is None
    assert session.get(Job, right.id).merged_into_id is None


def test_dedupe_apply_merges_and_unmerge_restores(client, session, make_job, admin_headers):
    left = make_job(
        source="remotive",
        external_id="c1",
        title="Data Engineer",
        company="Acme",
        description="Model the warehouse, build dbt pipelines, and answer questions with SQL for the ops team.",
    )
    right = make_job(
        source="greenhouse",
        external_id="c2",
        title="Data Engineer (Analytics)",
        company="Acme",
        description="Model the warehouse, build dbt pipelines, and answer questions with SQL for the ops team.",
    )

    response = client.post("/admin/dedupe", json={"dry_run": False}, headers=admin_headers)
    assert response.status_code == 200, response.text
    applied = response.json()["applied"]
    assert len(applied) == 1

    duplicate = applied[0]
    loser_id = duplicate["loser_job_id"]
    winner_id = duplicate["winner_job_id"]
    assert {loser_id, winner_id} == {str(left.id), str(right.id)}

    listing = client.get(f"/admin/jobs/{loser_id}/duplicates", headers=admin_headers)
    assert listing.status_code == 200
    assert len(listing.json()) == 1

    reverted = client.post(f"/admin/jobs/{loser_id}/unmerge", headers=admin_headers)
    assert reverted.status_code == 200, reverted.text
    assert reverted.json()["reverted_at"] is not None

    session.expire_all()
    assert session.get(Job, left.id).merged_into_id is None
    assert session.get(Job, right.id).merged_into_id is None


def test_merge_endpoint_refuses_an_unknown_job(client, make_job, admin_headers):
    job = make_job(source="a", external_id="m1", title="Engineer", company="Acme", description="x")
    missing = "00000000-0000-0000-0000-000000000000"

    response = client.post(
        f"/admin/jobs/{job.id}/merge", json={"into": missing}, headers=admin_headers
    )
    assert response.status_code == 404

    response = client.post(
        f"/admin/jobs/{job.id}/merge", json={"into": str(job.id)}, headers=admin_headers
    )
    assert response.status_code == 409


def test_run_log_is_readable(client, session, admin_headers):
    session.add(
        IngestionRun(
            source="remotive",
            full=True,
            status="guarded",
            fetched=30,
            baseline=100,
            started_at=datetime(2026, 12, 24, 9, 0, tzinfo=timezone.utc),
        )
    )
    session.commit()

    response = client.get("/admin/runs", headers=admin_headers)
    assert response.status_code == 200
    runs = response.json()
    assert runs[0]["source"] == "remotive"
    assert runs[0]["status"] == "guarded"
    assert runs[0]["baseline"] == 100
