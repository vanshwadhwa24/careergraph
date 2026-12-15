from __future__ import annotations

import uuid


def _set_profile(client, headers):
    response = client.put(
        "/profile",
        headers=headers,
        json={
            "headline": "Third-year CSE student, backend-heavy",
            "summary": "Python, SQL, APIs.",
            "target_roles": ["Backend Intern"],
            "skills": ["python", "fastapi", "postgresql", "sql"],
            "locations": ["remote"],
            "seniority": "intern",
            "min_salary": 20000,
            "years_experience": 0,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_profile_roundtrip(client, auth_headers):
    empty = client.get("/profile", headers=auth_headers)
    assert empty.status_code == 200
    assert empty.json()["skills"] == []

    saved = _set_profile(client, auth_headers)
    assert saved["skills"] == ["python", "fastapi", "postgresql", "sql"]

    again = client.get("/profile", headers=auth_headers)
    assert again.json()["seniority"] == "intern"


def test_search_returns_ranked_explanations(client, auth_headers, seeded_jobs):
    _set_profile(client, auth_headers)
    response = client.get("/jobs/search", params={"q": "python backend postgres"}, headers=auth_headers)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["count"] >= 1
    top = body["results"][0]
    assert top["job"]["title"] == "Senior Python Backend Engineer"
    assert top["score"] > 0
    assert top["factors"]
    assert any(factor["name"] == "skills" for factor in top["factors"])
    assert isinstance(top["gaps"], list)


def test_save_and_dismiss_flow(client, auth_headers, seeded_jobs):
    _set_profile(client, auth_headers)
    results = client.get("/jobs/search", params={"q": "python backend"}, headers=auth_headers).json()["results"]
    job_id = results[0]["job"]["id"]

    saved = client.post(f"/jobs/{job_id}/save", headers=auth_headers, json={"note": "apply tonight"})
    assert saved.status_code == 201
    shortlist = client.get("/jobs/saved", headers=auth_headers).json()
    assert [item["id"] for item in shortlist] == [job_id]

    unsaved = client.delete(f"/jobs/{job_id}/save", headers=auth_headers)
    assert unsaved.status_code == 204
    assert client.get("/jobs/saved", headers=auth_headers).json() == []

    dismissed = client.post(f"/jobs/{job_id}/dismiss", headers=auth_headers, json={"reason": "too senior"})
    assert dismissed.status_code == 201
    after = client.get("/jobs/search", params={"q": "python backend"}, headers=auth_headers).json()
    assert job_id not in [item["job"]["id"] for item in after["results"]]


def test_unknown_job_is_404(client, auth_headers):
    response = client.get(f"/jobs/{uuid.uuid4()}", headers=auth_headers)
    assert response.status_code == 404


def test_conversation_endpoint_returns_reply(client, auth_headers, seeded_jobs):
    _set_profile(client, auth_headers)
    created = client.post("/conversations", headers=auth_headers)
    assert created.status_code == 201
    conversation_id = created.json()["id"]

    reply = client.post(
        f"/conversations/{conversation_id}/messages",
        headers=auth_headers,
        json={"message": "I want a remote python backend role"},
    )
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["reply"]
    assert body["conversation_id"] == conversation_id

    detail = client.get(f"/conversations/{conversation_id}", headers=auth_headers).json()
    roles = [message["role"] for message in detail["messages"]]
    assert roles[0] == "user"
    assert "assistant" in roles
