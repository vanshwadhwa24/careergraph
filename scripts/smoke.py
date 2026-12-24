"""Smoke a deployed instance end to end.

    python -m scripts.smoke https://careergraph.onrender.com

Registers a throwaway account, searches, saves a result, records an event,
compares two results and asks for the metrics endpoint. Every step prints the
status and the first thing that went wrong, so a broken deploy says where.
"""

from __future__ import annotations

import sys
import uuid

import httpx


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m scripts.smoke <base-url>", file=sys.stderr)
        return 2
    base = sys.argv[1].rstrip("/")
    email = f"smoke-{uuid.uuid4().hex[:8]}@example.com"
    failures: list[str] = []

    def check(name: str, response: httpx.Response, expected: int | tuple[int, ...] = 200) -> dict | list | None:
        wanted = (expected,) if isinstance(expected, int) else expected
        ok = response.status_code in wanted
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {response.status_code}")
        if not ok:
            failures.append(f"{name}: {response.status_code} {response.text[:200]}")
            return None
        try:
            return response.json()
        except ValueError:
            return None

    with httpx.Client(base_url=base, timeout=30.0) as client:
        check("health", client.get("/health"))
        check("metrics", client.get("/metrics"))

        registered = check(
            "register",
            client.post("/auth/register", json={"email": email, "password": "password123"}),
            (201, 409),
        )
        token_response = check(
            "token", client.post("/auth/token", json={"email": email, "password": "password123"})
        )
        if not token_response:
            return 1
        headers = {"authorization": f"Bearer {token_response['access_token']}"}

        search = check("search", client.get("/jobs/search?q=python%20backend&limit=5", headers=headers))
        results = (search or {}).get("results", [])
        if len(results) < 2:
            failures.append("search returned fewer than two results; the corpus may be empty")
        else:
            first, second = results[0]["job"]["id"], results[1]["job"]["id"]
            check("job detail", client.get(f"/jobs/{first}", headers=headers))
            check("save", client.post(f"/jobs/{first}/save", json={"note": "smoke"}, headers=headers), 201)
            check(
                "event",
                client.post(
                    f"/jobs/{first}/events",
                    json={"kind": "click", "idempotency_key": uuid.uuid4().hex},
                    headers=headers,
                ),
                201,
            )
            check("compare", client.get(f"/jobs/compare?ids={first},{second}", headers=headers))
            check("problem+json", client.get("/jobs/00000000-0000-0000-0000-000000000000", headers=headers), 404)

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print("\nsmoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
