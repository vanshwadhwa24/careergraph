from __future__ import annotations

import json
import pathlib

import pytest
from sqlalchemy import func, select

from app.models import DismissedJob, Job, JobDuplicate, SavedJob
from app.services.dedupe import (
    DEFAULT_APPLY_THRESHOLD,
    DEFAULT_TITLE_THRESHOLD,
    DuplicateError,
    calibration_report,
    duplicate_rate,
    find_candidates,
    merge_jobs,
    score_pair,
    seniority_signature,
    title_similarity,
    unmerge,
)
from app.services.ingest import NormalizedJob, upsert_jobs
from app.services.search import dismissed_job_ids, saved_job_ids

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "dedupe_pairs.json"


def snapshot(job: Job) -> dict:
    values = {}
    for column in Job.__table__.columns:
        value = getattr(job, column.name)
        if column.name == "embedding" and value is not None:
            value = tuple(round(float(x), 6) for x in value)
        values[column.name] = value
    return values


def test_normalised_identity_is_generated_by_the_database(make_job):
    job = make_job(
        external_id="n1",
        title="Senior Software Engineer (Python)!",
        company="ACME PVT. LTD.",
        description="x",
    )
    assert job.title_norm == "senior software engineer python"
    assert job.company_norm == "acme"

    other = make_job(external_id="n2", title="Data Engineer", company="Acme, Inc.", description="y")
    assert other.company_norm == job.company_norm


def test_seniority_signature_separates_levels():
    assert seniority_signature("Senior Software Engineer") == ("senior",)
    assert seniority_signature("Sr. Software Engineer") == ("senior",)
    assert seniority_signature("Software Engineer II") == ("level2",)
    assert seniority_signature("Software Engineer 2") == ("level2",)
    assert seniority_signature("Software Engineer") == ()
    assert seniority_signature("Software Engineer II") != seniority_signature("Software Engineer III")
    # A qualifier in brackets is the same job; an extra level word is not.
    assert title_similarity("Senior Backend Engineer", "Senior Backend Engineer (Python)") > 0.9
    assert title_similarity("Backend Engineer", "Frontend Engineer") < 0.6


def test_candidates_block_on_company_and_keep_seniority_apart(session, make_job):
    left = make_job(
        source="remotive",
        external_id="r1",
        title="Senior Backend Engineer",
        company="Acme, Inc.",
        description="Build Python services on Postgres and own the API.",
    )
    right = make_job(
        source="greenhouse",
        external_id="g1",
        title="Senior Backend Engineer (Python)",
        company="Acme Inc",
        description="Own Python services on Postgres and the public API.",
    )
    junior = make_job(
        source="greenhouse",
        external_id="g2",
        title="Software Engineer II",
        company="Acme Inc",
        description="Build Python services on Postgres and own the API.",
    )
    elsewhere = make_job(
        source="greenhouse",
        external_id="g3",
        title="Senior Backend Engineer",
        company="Globex",
        description="Build Python services on Postgres and own the API.",
    )

    candidates = find_candidates(session)
    pairs = {frozenset((candidate.loser.id, candidate.winner.id)) for candidate in candidates}
    assert frozenset((left.id, right.id)) in pairs
    assert frozenset((left.id, junior.id)) not in pairs
    assert frozenset((left.id, elsewhere.id)) not in pairs

    near_duplicate = next(
        candidate
        for candidate in candidates
        if frozenset((candidate.loser.id, candidate.winner.id)) == frozenset((left.id, right.id))
    )
    assert near_duplicate.method == "trigram"
    assert near_duplicate.seniority_mismatch is False
    assert near_duplicate.score >= DEFAULT_APPLY_THRESHOLD


def test_a_pair_with_different_seniority_markers_is_review_only(session, make_job):
    plain = make_job(
        source="remotive",
        external_id="p1",
        title="Software Engineer",
        company="Acme",
        description="Build services in Python.",
    )
    senior = make_job(
        source="greenhouse",
        external_id="p2",
        title="Senior Software Engineer",
        company="Acme",
        description="Build services in Python.",
    )
    candidates = find_candidates(session)
    pair = next(
        candidate
        for candidate in candidates
        if frozenset((candidate.loser.id, candidate.winner.id)) == frozenset((plain.id, senior.id))
    )
    assert pair.seniority_mismatch is True
    assert "review-only" in pair.reason


def test_merge_keeps_the_richer_record_and_hides_the_loser(session, user, make_job, embedder):
    loser = make_job(
        source="remotive",
        external_id="l1",
        title="Backend Engineer",
        company="Acme",
        description="A long description that explains the role in real detail, with the stack, the team and the salary band.",
        salary_min=60000,
        salary_max=80000,
        tags=["python", "postgres"],
    )
    winner = make_job(
        source="greenhouse",
        external_id="w1",
        title="Backend Engineer",
        company="Acme",
        description="Short.",
        tags=["python"],
    )

    duplicate = merge_jobs(
        session, loser=loser, winner=winner, method="trigram", score=0.91, actor="test"
    )
    session.commit()
    session.refresh(loser)
    session.refresh(winner)

    assert winner.description == loser.description
    assert (winner.salary_min, winner.salary_max) == (60000, 80000)
    assert winner.tags == ["python", "postgres"]
    assert loser.merged_into_id == winner.id
    assert duplicate.winner_before["description"] == "Short."

    from app.services.search import search_jobs

    outcome = search_jobs(session, user, embedder, "backend engineer", limit=10)
    result_ids = {result.job.id for result in outcome.results}
    assert winner.id in result_ids
    assert loser.id not in result_ids


def test_unmerge_restores_both_rows_exactly(session, make_job):
    loser = make_job(
        source="remotive",
        external_id="u1",
        title="Backend Engineer",
        company="Acme",
        description="The longer description of the two, with details.",
        salary_min=70000,
        salary_max=90000,
    )
    winner = make_job(
        source="greenhouse",
        external_id="u2",
        title="Backend Engineer",
        company="Acme",
        description="Short.",
    )

    before_loser, before_winner = snapshot(loser), snapshot(winner)

    duplicate = merge_jobs(session, loser=loser, winner=winner, method="trigram", score=0.9, actor="test")
    session.commit()
    assert snapshot(winner) != before_winner

    unmerge(session, duplicate)
    session.commit()
    session.refresh(loser)
    session.refresh(winner)

    assert snapshot(winner) == before_winner
    assert snapshot(loser) == before_loser
    assert duplicate.reverted_at is not None


def test_unmerge_then_reingest_does_not_resurrect_a_row(session, make_job, embedder):
    """The test that matters: a merge must not change the loser's identity."""
    loser = make_job(
        source="remotive",
        external_id="42",
        title="Backend Engineer",
        company="Acme",
        description="Build services.",
        content_hash="hash-42",
    )
    winner = make_job(
        source="greenhouse",
        external_id="g7",
        title="Backend Engineer",
        company="Acme",
        description="Build services in Python.",
    )

    duplicate = merge_jobs(session, loser=loser, winner=winner, method="trigram", score=0.9, actor="test")
    session.commit()
    unmerge(session, duplicate)
    session.commit()

    before = session.scalar(select(func.count()).select_from(Job))
    normalized = NormalizedJob(
        source="remotive",
        external_id="42",
        title="Backend Engineer",
        company="Acme",
        location="",
        remote=True,
        employment_type="",
        category="",
        salary_min=None,
        salary_max=None,
        salary_currency="",
        description="Build services.",
        tags=[],
        url="",
        posted_at=None,
        content_hash="hash-42",
    )
    stats = upsert_jobs(session, [normalized], embedder)
    session.commit()

    assert stats.inserted == 0
    assert session.scalar(select(func.count()).select_from(Job)) == before == 2
    restored = session.get(Job, loser.id)
    assert restored is not None
    assert restored.external_id == "42"
    assert restored.merged_into_id is None
    assert restored.status == "active"


def test_merge_refuses_self_and_double_merges(session, make_job):
    first = make_job(source="a", external_id="1", title="Engineer", company="Acme", description="x")
    second = make_job(source="b", external_id="2", title="Engineer", company="Acme", description="y")
    third = make_job(source="c", external_id="3", title="Engineer", company="Acme", description="z")

    with pytest.raises(DuplicateError):
        merge_jobs(session, loser=first, winner=first, method="manual", score=1.0, actor="test")

    merge_jobs(session, loser=first, winner=second, method="manual", score=1.0, actor="test")
    session.commit()

    with pytest.raises(DuplicateError):
        merge_jobs(session, loser=first, winner=third, method="manual", score=1.0, actor="test")
    with pytest.raises(DuplicateError):
        merge_jobs(session, loser=third, winner=first, method="manual", score=1.0, actor="test")


def test_a_merge_never_drops_a_location(session, make_job):
    """One employer, one requisition, nine territories: the merge keeps all nine."""
    winner = make_job(
        source="jobicy",
        external_id="loc-1",
        title="Staff Nurse Practitioner",
        company="Acme Health",
        description="Remote telehealth role.",
        location="Guam",
        locations=["Guam"],
    )
    loser = make_job(
        source="jobicy",
        external_id="loc-2",
        title="Staff Nurse Practitioner",
        company="Acme Health",
        description="Remote telehealth role.",
        location="Wyoming",
        locations=["Wyoming"],
    )
    before_loser = snapshot(loser)

    duplicate = merge_jobs(session, loser=loser, winner=winner, method="trigram", score=0.9, actor="test")
    session.commit()
    session.refresh(winner)

    assert winner.locations == ["Guam", "Wyoming"]
    # The display location stays the winner's own; nothing is rewritten to a
    # joined string.
    assert winner.location == "Guam"

    unmerge(session, duplicate)
    session.commit()
    session.refresh(winner)
    session.refresh(loser)
    assert winner.locations == ["Guam"]
    assert snapshot(loser) == before_loser


def test_a_location_filter_matches_any_of_a_postings_locations(session, user, make_job, embedder):
    make_job(
        source="jobicy",
        external_id="multi-1",
        title="Backend Engineer",
        company="Acme",
        description="Build services in Python.",
        location="Guam",
        locations=["Guam", "Wyoming"],
    )
    from app.services.retrieval import SearchFilters
    from app.services.search import search_jobs

    outcome = search_jobs(
        session, user, embedder, "backend engineer", filters=SearchFilters(location="Wyoming"), limit=5
    )
    assert [result.job.title for result in outcome.results] == ["Backend Engineer"]


def test_saved_and_dismissed_follow_the_merge(session, user, make_job):
    loser = make_job(source="a", external_id="s1", title="Engineer", company="Acme", description="x")
    winner = make_job(source="b", external_id="s2", title="Engineer", company="Acme", description="y")
    session.add(SavedJob(user_id=user.id, job_id=loser.id))
    session.commit()

    merge_jobs(session, loser=loser, winner=winner, method="manual", score=1.0, actor="test")
    session.commit()

    # A saved loser is shown as the winner that absorbed it...
    assert winner.id in saved_job_ids(session, user)

    # ...and a dismissed loser keeps its copy out of later searches.
    session.add(DismissedJob(user_id=user.id, job_id=loser.id))
    session.commit()
    assert winner.id in dismissed_job_ids(session, user)


def test_duplicate_rate_counts_merges_against_the_live_corpus(session, make_job):
    loser = make_job(source="a", external_id="d1", title="Engineer", company="Acme", description="x")
    winner = make_job(source="b", external_id="d2", title="Engineer", company="Acme", description="y")
    make_job(source="c", external_id="d3", title="Analyst", company="Acme", description="z")

    merge_jobs(session, loser=loser, winner=winner, method="manual", score=1.0, actor="test")
    session.commit()

    report = duplicate_rate(session)
    assert report["live_jobs"] == 3
    assert report["merged_jobs"] == 1
    assert report["duplicate_rate"] == round(1 / 3, 4)


def test_thresholds_are_chosen_on_the_fit_split_and_reported_on_the_holdout(capsys):
    """The shipped thresholds were picked on the fit pairs only.

    Reporting on the pairs that chose the threshold measures the fit. The
    numbers that mean anything are the holdout ones, and they are printed so a
    reader can see how few duplicates that actually is.
    """
    pairs = json.loads(FIXTURE.read_text())
    fit = calibration_report(pairs, title_threshold=DEFAULT_TITLE_THRESHOLD, split="fit")
    holdout = calibration_report(pairs, title_threshold=DEFAULT_TITLE_THRESHOLD, split="holdout")

    at_default_fit = next(row for row in fit if row["threshold"] == DEFAULT_APPLY_THRESHOLD)
    at_default_holdout = next(row for row in holdout if row["threshold"] == DEFAULT_APPLY_THRESHOLD)

    with capsys.disabled():
        for name, rows in (("fit (thresholds chosen here)", fit), ("holdout (reported)", holdout)):
            print("\n%s, title gate %.2f:" % (name, DEFAULT_TITLE_THRESHOLD))
            for row in rows:
                print(
                    "  threshold %.2f  precision %.3f  recall %.3f  (%d TP, %d FP of %d duplicates)"
                    % (
                        row["threshold"],
                        row["precision"],
                        row["recall"],
                        row["true_positives"],
                        row["false_positives"],
                        row["positives"],
                    )
                )

    # The fit split picks the threshold; the holdout has to agree.
    assert at_default_fit["precision"] >= 0.95
    assert at_default_fit["recall"] >= 0.8
    assert at_default_holdout["precision"] >= 0.9
    assert at_default_holdout["recall"] >= 0.75


def test_the_trigram_blocking_index_is_used(session):
    """The near-duplicate block must be an index scan, not a table scan."""
    from sqlalchemy import text

    session.execute(text("SET LOCAL enable_seqscan = off"))
    plan = "\n".join(
        row[0]
        for row in session.execute(
            text("EXPLAIN SELECT id FROM jobs WHERE title_norm % 'senior backend engineer'")
        )
    )
    assert "ix_jobs_title_trgm" in plan, plan
    # And the extension the operator needs is really installed.
    assert session.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'pg_trgm'"))


def test_score_pair_flags_seniority_mismatch():
    combined, title, description, mismatch = score_pair(
        left_title="Senior Software Engineer",
        left_description="Build services in Python on Postgres.",
        right_title="Software Engineer II",
        right_description="Build services in Python on Postgres.",
    )
    assert mismatch is True
    assert title < DEFAULT_TITLE_THRESHOLD
