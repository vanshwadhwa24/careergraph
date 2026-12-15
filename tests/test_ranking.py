from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.models import Job, Profile
from app.services.ranking import WEIGHTS, score_job
from app.services.retrieval import RetrievedJob


def _job(**overrides) -> Job:
    defaults = dict(
        title="Backend Engineer",
        company="Acme",
        location="Worldwide",
        remote=True,
        employment_type="full_time",
        category="Software Development",
        salary_min=40000,
        salary_max=60000,
        salary_currency="USD",
        description="Python, FastAPI and Postgres.",
        tags=["python", "fastapi"],
        url="https://example.com/job",
        posted_at=datetime.now(timezone.utc) - timedelta(days=3),
        source="test",
        external_id="1",
        content_hash="x",
        tags_text="python fastapi",
    )
    defaults.update(overrides)
    return Job(**defaults)


def _profile(**overrides) -> Profile:
    defaults = dict(
        headline="Third-year CSE student",
        summary="",
        target_roles=["Backend Intern"],
        skills=["python", "fastapi", "postgresql"],
        locations=["remote"],
        seniority="intern",
        min_salary=25000,
        years_experience=0,
    )
    defaults.update(overrides)
    return Profile(**defaults)


def test_score_is_the_sum_of_its_factors():
    scored = score_job(_profile(), RetrievedJob(job=_job(), keyword_score=1.0, vector_distance=0.1))
    assert abs(scored.score - sum(f.contribution for f in scored.factors)) < 1e-6
    assert set(f.name for f in scored.factors) == set(WEIGHTS)
    assert scored.semantic_similarity > 0.8


def test_missing_skills_show_up_as_gaps():
    profile = _profile(skills=["python", "kubernetes", "terraform"])
    scored = score_job(profile, RetrievedJob(job=_job(), keyword_score=0.5, vector_distance=0.4))
    assert any("kubernetes" in gap for gap in scored.gaps)
    skills_factor = next(f for f in scored.factors if f.name == "skills")
    assert "1/3" in skills_factor.detail


def test_salary_floor_and_seniority_gaps():
    profile = _profile(min_salary=90000)
    scored = score_job(profile, RetrievedJob(job=_job(), keyword_score=0.2, vector_distance=0.6))
    assert any("salary below" in gap for gap in scored.gaps)

    senior = _job(title="Senior Staff Engineer")
    scored_senior = score_job(_profile(), RetrievedJob(job=senior, keyword_score=0.2, vector_distance=0.6))
    assert any("above your intern target" in gap for gap in scored_senior.gaps)


def test_recency_decays_with_age():
    fresh = score_job(_profile(), RetrievedJob(job=_job(), keyword_score=0.5, vector_distance=0.3))
    old_job = _job(posted_at=datetime.now(timezone.utc) - timedelta(days=180))
    old = score_job(_profile(), RetrievedJob(job=old_job, keyword_score=0.5, vector_distance=0.3))
    fresh_recency = next(f for f in fresh.factors if f.name == "recency").contribution
    old_recency = next(f for f in old.factors if f.name == "recency").contribution
    assert fresh_recency > old_recency
