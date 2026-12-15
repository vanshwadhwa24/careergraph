from __future__ import annotations


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"


def test_register_token_and_me(client):
    created = client.post("/auth/register", json={"email": "new@example.com", "password": "password123"})
    assert created.status_code == 201, created.text
    assert created.json()["email"] == "new@example.com"

    duplicate = client.post("/auth/register", json={"email": "new@example.com", "password": "password123"})
    assert duplicate.status_code == 409

    token = client.post("/auth/token", json={"email": "new@example.com", "password": "password123"})
    assert token.status_code == 200
    access_token = token.json()["access_token"]

    me = client.get("/auth/me", headers={"Authorization": f"Bearer {access_token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "new@example.com"


def test_bad_password_is_rejected(client, user):
    response = client.post("/auth/token", json={"email": user.email, "password": "wrong-password"})
    assert response.status_code == 401


def test_protected_route_needs_token(client):
    assert client.get("/profile").status_code == 401
    assert client.get("/profile", headers={"Authorization": "Bearer nonsense"}).status_code == 401


def test_metrics_endpoint(client):
    client.get("/health")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "careergraph_requests_total" in response.text
