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


def test_a_deleted_fact_is_not_recreated_by_the_evidence_that_was_deleted(session, user):
    """The deletion is an evidence cutoff: what was said before it stays deleted."""
    store = PreferenceStore(session)
    row = store.upsert(
        user,
        LearnedPreference(kind="salary", key="floor", value={"min": 40000}, confidence=0.9, quote="nothing under 40k"),
    )
    session.commit()
    store.delete(user, row)
    session.commit()

    before_deletion = row.created_at
    again = store.upsert(
        user,
        LearnedPreference(kind="salary", key="floor", value={"min": 50000}, confidence=0.9, quote="nothing under 50k"),
        evidence_at=before_deletion,
    )
    session.commit()

    assert again is None
    assert session.query(Preference).count() == 0


def test_a_deleted_fact_can_come_back_from_new_evidence(session, user):
    """Deleting a fact must not lock the user out of changing their mind later."""
    from datetime import timedelta

    store = PreferenceStore(session)
    row = store.upsert(
        user,
        LearnedPreference(kind="salary", key="floor", value={"min": 40000}, confidence=0.9, quote="nothing under 40k"),
    )
    session.commit()
    deleted_at = row.created_at
    store.delete(user, row)
    session.commit()

    later = store.upsert(
        user,
        LearnedPreference(kind="salary", key="floor", value={"min": 50000}, confidence=0.9, quote="nothing under 50k"),
        evidence_at=deleted_at + timedelta(seconds=1),
    )
    session.commit()

    assert later is not None
    assert later.value == {"min": 50000}


def test_a_superseded_fact_keeps_the_version_it_replaced(session, user):
    store = PreferenceStore(session)
    store.upsert(
        user,
        LearnedPreference(kind="role", key="focus", value={"text": "backend"}, confidence=0.8, quote="backend roles"),
    )
    session.commit()
    store.upsert(
        user,
        LearnedPreference(kind="role", key="focus", value={"text": "platform"}, confidence=0.8, quote="actually platform work"),
    )
    session.commit()

    assert session.query(Preference).count() == 1
    history = store.history(user)
    assert [entry.value for entry in history] == [{"text": "backend"}]
    assert history[0].quote == "backend roles"


def test_history_is_visible_over_the_api(client, auth_headers, session, user):
    store = PreferenceStore(session)
    store.upsert(user, LearnedPreference(kind="role", key="focus", value={"text": "backend"}, confidence=0.8, quote="backend"))
    session.commit()
    store.upsert(user, LearnedPreference(kind="role", key="focus", value={"text": "platform"}, confidence=0.8, quote="platform"))
    session.commit()

    body = client.get("/memory/history", headers=auth_headers).json()
    assert len(body) == 1
    assert body[0]["value"] == {"text": "backend"}
    assert body[0]["superseded_at"]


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
