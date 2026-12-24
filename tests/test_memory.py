from __future__ import annotations

from app.models import Preference, PreferenceTombstone
from app.services.memory import LearnedPreference, PreferenceStore


def test_a_fact_without_a_quote_is_not_stored(session, user):
    store = PreferenceStore(session)
    assert store.upsert(user, LearnedPreference(kind="role", key="backend", value={"text": "backend"}, confidence=0.8, quote="")) is None
    assert session.query(Preference).count() == 0


def test_a_fact_keeps_the_sentence_it_came_from(session, user):
    store = PreferenceStore(session)
    row = store.upsert(
        user,
        LearnedPreference(
            kind="role",
            key="backend",
            value={"text": "backend engineer"},
            confidence=0.8,
            quote="only backend engineer roles please",
        ),
    )
    session.commit()
    assert row.quote == "only backend engineer roles please"


def test_memory_endpoints_list_confirm_and_delete(client, auth_headers, session, user):
    store = PreferenceStore(session)
    row = store.upsert(
        user,
        LearnedPreference(kind="location", key="remote", value={"text": "remote"}, confidence=0.9, quote="remote only"),
    )
    session.commit()

    listing = client.get("/memory", headers=auth_headers)
    assert listing.status_code == 200
    body = listing.json()
    assert len(body) == 1
    assert body[0]["quote"] == "remote only"
    assert body[0]["confirmed"] is False

    confirmed = client.post(f"/memory/{row.id}/confirm", headers=auth_headers)
    assert confirmed.status_code == 200
    assert confirmed.json()["confirmed"] is True

    deleted = client.delete(f"/memory/{row.id}", headers=auth_headers)
    assert deleted.status_code == 204
    assert client.get("/memory", headers=auth_headers).json() == []
    assert session.query(PreferenceTombstone).count() == 1


def test_a_deleted_fact_is_not_recreated_by_saying_it_again(session, user):
    store = PreferenceStore(session)
    row = store.upsert(
        user,
        LearnedPreference(kind="salary", key="floor", value={"min": 40000}, confidence=0.9, quote="nothing under 40k"),
    )
    session.commit()
    store.delete(user, row)
    session.commit()

    again = store.upsert(
        user,
        LearnedPreference(kind="salary", key="floor", value={"min": 50000}, confidence=0.9, quote="nothing under 50k"),
    )
    session.commit()

    assert again is None
    assert session.query(Preference).count() == 0


def test_one_users_memory_is_not_another_users(client, auth_headers, session, user):
    from app.models import User
    from app.security import create_token, hash_password

    other = User(email="other@example.com", password_hash=hash_password("password123"))
    session.add(other)
    session.commit()

    store = PreferenceStore(session)
    mine = store.upsert(
        user, LearnedPreference(kind="role", key="mine", value={}, confidence=0.9, quote="mine")
    )
    session.commit()

    other_headers = {"authorization": f"Bearer {create_token(other.id)}"}
    assert client.get("/memory", headers=other_headers).json() == []
    assert client.delete(f"/memory/{mine.id}", headers=other_headers).status_code == 404
