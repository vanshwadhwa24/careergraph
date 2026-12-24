from __future__ import annotations

import pytest

from app.models import Job
from app.services.dedupe import find_candidates, merge_jobs
from app.services.ingest import NormalizedJob, parse_locations, upsert_jobs

LONG = "Staff Psychiatric Mental Health Nurse Practitioner (PMHNP) — Remote | Telehealth | Full-Time or Part-Time"


@pytest.mark.parametrize(
    "title,expected_title,expected_places",
    [
        (f"{LONG} | Wyoming", LONG, ["Wyoming"]),
        (f"{LONG} | Commonwealth of the Northern Mariana Islands", LONG, ["Commonwealth of the Northern Mariana Islands"]),
        (f"{LONG} | U.S. Virgin Islands", LONG, ["U.S. Virgin Islands"]),
        ("Senior Engineer, Texas", "Senior Engineer", ["Texas"]),
        ("Analyst | Texas | Guam", "Analyst", ["Texas", "Guam"]),
        # Not a place: the tail is left alone rather than guessed at.
        ("Clinical Specialist - TAVR - AU", "Clinical Specialist - TAVR - AU", []),
        # A place in the middle of a title is not a location suffix.
        ("New York Times Backend Engineer", "New York Times Backend Engineer", []),
    ],
)
def test_parse_locations_takes_only_a_trailing_place(title, expected_title, expected_places):
    cleaned, places = parse_locations(title)
    assert cleaned == expected_title
    assert places == expected_places


def test_a_trailing_place_falls_back_to_the_feeds_geo():
    cleaned, places = parse_locations("Backend Engineer", "USA")
    assert cleaned == "Backend Engineer"
    assert places == ["USA"]


def test_a_long_title_differing_only_by_state_still_merges(session, embedder):
    """The recall hole this parse closes: a state is a tiny part of a long title."""
    places = ["Wyoming", "Guam", "Puerto Rico"]
    jobs = []
    for index, place in enumerate(places):
        title, locations = parse_locations(f"{LONG} | {place}", "USA")
        jobs.append(
            NormalizedJob(
                source="jobicy",
                external_id=f"long-{index}",
                title=title,
                company="Acme Health",
                location="USA",
                locations=locations,
                remote=True,
                employment_type="full-time",
                category="Healthcare",
                salary_min=None,
                salary_max=None,
                salary_currency="",
                description="Remote telehealth role covering the whole state.",
                tags=["nursing"],
                url=f"https://jobicy.com/jobs/{index}",
                posted_at=None,
                content_hash=f"long-hash-{index}",
            )
        )
    upsert_jobs(session, jobs, embedder)
    session.commit()

    candidates = find_candidates(session)
    assert candidates, "the three variants must be found"
    top = candidates[0]
    assert top.title_similarity >= 0.99, top.title_similarity
    assert top.seniority_mismatch is False

    # Merge the cluster the way the CLI does, then check nothing was lost.
    for candidate in find_candidates(session):
        if candidate.score < 0.72 or candidate.seniority_mismatch:
            continue
        try:
            merge_jobs(session, loser=candidate.loser, winner=candidate.winner, method=candidate.method, score=candidate.score, actor="test")
        except Exception:
            continue
    session.commit()

    winners = session.query(Job).filter(Job.merged_into_id.is_(None)).all()
    assert len(winners) == 1
    assert sorted(winners[0].locations) == sorted(places)
