from __future__ import annotations

import pytest

from app.config import get_settings
from app.models import JobEvent
from app.security import reset_rate_limits


@pytest.fixture(autouse=True)
def fresh_rate_limits():
    reset_rate_limits()
    yield
    reset_rate_limits()


def test_compare_returns_the_jobs_in_the_order_asked_for(client, auth_headers, seeded_jobs):
    first, second, third = seeded_jobs
    response = client.get(
        f"/jobs/compare?ids={third.id},{first.id}", headers=auth_headers
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [item["job"]["id"] for item in body] == [str(third.id), str(first.id)]
    assert body[0]["factors"], "a comparison still explains each side"


def test_compare_rejects_one_id_five_ids_and_unknown_ids(client, auth_headers, seeded_jobs, make_job):
    one = client.get(f"/jobs/compare?ids={seeded_jobs[0].id}", headers=auth_headers)
    assert one.status_code == 400
    assert one.headers["content-type"].startswith("application/problem+json")
    assert one.json()["code"] == "bad_request"

    extra = [
        make_job(source="test", external_id=f"compare-{index}", title=f"Role {index}", company="Acme", description="x")
        for index in range(2)
    ]
    five_ids = ",".join(str(job.id) for job in [*seeded_jobs, *extra])
    over = client.get(f"/jobs/compare?ids={five_ids}", headers=auth_headers)
    assert over.status_code == 400
    assert "between 2 and 4" in over.json()["detail"]

    unknown = client.get(
        f"/jobs/compare?ids={seeded_jobs[0].id},00000000-0000-0000-0000-000000000000",
        headers=auth_headers,
    )
    assert unknown.status_code == 404
    assert unknown.json()["code"] == "not_found"

    assert client.get("/jobs/compare?ids=nope,nada", headers=auth_headers).status_code == 400


def test_an_event_is_written_once_per_idempotency_key(client, auth_headers, seeded_jobs, session):
    job = seeded_jobs[0]
    payload = {"kind": "click", "idempotency_key": "click-1"}

    first = client.post(f"/jobs/{job.id}/events", json=payload, headers=auth_headers)
    assert first.status_code == 201, first.text
    assert first.json()["duplicate"] is False

    again = client.post(f"/jobs/{job.id}/events", json=payload, headers=auth_headers)
    assert again.status_code == 201
    assert again.json()["duplicate"] is True
    assert again.json()["id"] == first.json()["id"]

    other = client.post(
        f"/jobs/{job.id}/events", json={"kind": "click", "idempotency_key": "click-2"}, headers=auth_headers
    )
    assert other.json()["id"] != first.json()["id"]

    rows = session.query(JobEvent).all()
    assert len(rows) == 2
    assert all(row.request_id for row in rows), "an event can be traced to the response that made it"


def test_an_event_needs_a_job_that_exists_and_a_valid_kind(client, auth_headers, seeded_jobs):
    missing = client.post(
        "/jobs/00000000-0000-0000-0000-000000000000/events",
        json={"kind": "click"},
        headers=auth_headers,
    )
    assert missing.status_code == 404

    bad_kind = client.post(
        f"/jobs/{seeded_jobs[0].id}/events", json={"kind": "teleport"}, headers=auth_headers
    )
    assert bad_kind.status_code == 422
    assert bad_kind.json()["code"] == "validation_error"


def test_errors_are_problem_json_with_a_code_and_a_request_id(client):
    response = client.get("/jobs/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 401
    assert response.headers["content-type"].startswith("application/problem+json")
    body = response.json()
    assert body["code"] == "unauthorized"
    assert body["status"] == 401
    assert body["request_id"]
    assert response.headers["x-request-id"] == body["request_id"]


def test_the_rate_limit_stops_a_runaway_client(client, auth_headers, seeded_jobs, monkeypatch):
    monkeypatch.setattr(get_settings(), "rate_limit_per_minute", 3)
    reset_rate_limits()

    statuses = [
        client.get(f"/jobs/{seeded_jobs[0].id}", headers=auth_headers).status_code for _ in range(4)
    ]
    assert statuses[:3] == [200, 200, 200]
    assert statuses[3] == 429

    blocked = client.get(f"/jobs/{seeded_jobs[0].id}", headers=auth_headers)
    assert blocked.headers["retry-after"]
    assert blocked.json()["code"] == "rate_limited"


def test_the_checked_in_openapi_matches_the_app():
    """API.md is generated from this file; drift is a documentation bug."""
    import json
    import pathlib

    from app.main import app

    checked_in = json.loads((pathlib.Path(__file__).parent.parent / "openapi.json").read_text())
    assert checked_in == app.openapi(), "run python -m scripts.openapi"
    paths = checked_in["paths"]
    assert "/jobs/compare" in paths
    assert "/jobs/{job_id}/events" in paths
