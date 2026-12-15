"""Explainable candidate-job scoring.

Every score is a weighted sum of named factors, and every factor keeps the
sentence that explains it, so the API can show why a job ranked where it did
and which requirements the candidate does not yet meet.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ..models import Job, Profile
from .retrieval import RetrievedJob, semantic_similarity

WEIGHTS = {
    "semantic": 0.30,
    "keyword": 0.15,
    "skills": 0.30,
    "location": 0.10,
    "recency": 0.10,
    "salary": 0.05,
}

TOKEN_RE = re.compile(r"[a-z0-9+#.]{2,}")

SENIORITY_LADDERS = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "lead": 4,
    "principal": 5,
}


@dataclass
class Factor:
    name: str
    contribution: float
    detail: str


@dataclass
class ScoredJob:
    job: Job
    score: float
    semantic_similarity: float
    factors: list[Factor] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall((text or "").lower()))


def _skill_hits(profile: Profile, job: Job) -> tuple[list[str], list[str]]:
    """Return (matched, missing) for the profile's skills against the job."""
    wanted = [s.strip().lower() for s in (profile.skills or []) if s and s.strip()]
    if not wanted:
        return [], []
    haystack = _tokens(" ".join([job.title, job.company, job.description, " ".join(job.tags or [])]))
    matched, missing = [], []
    for skill in wanted:
        parts = _tokens(skill) or {skill}
        (matched if parts <= haystack else missing).append(skill)
    return matched, missing


def _location_factor(profile: Profile, job: Job) -> tuple[float, str]:
    locations = [loc.strip().lower() for loc in (profile.locations or []) if loc.strip()]
    job_location = (job.location or "").lower()
    if job.remote and (not locations or any("remote" in loc for loc in locations)):
        return 1.0, "remote, which matches what you asked for"
    if not locations:
        return 0.6, "no location preference set"
    for loc in locations:
        if loc in job_location:
            return 1.0, f"in {job.location}"
    if job.remote:
        return 0.7, "remote, outside your listed locations"
    return 0.2, f"in {job.location}, away from {', '.join(profile.locations or [])}"


def _recency_factor(job: Job, now: datetime) -> tuple[float, str]:
    if not job.posted_at:
        return 0.5, "posting date unknown"
    posted = job.posted_at if job.posted_at.tzinfo else job.posted_at.replace(tzinfo=timezone.utc)
    days = max(0.0, (now - posted).total_seconds() / 86_400)
    score = math.exp(-days / 30.0)
    return score, f"posted {int(days)} day(s) ago"


def _salary_factor(profile: Profile, job: Job) -> tuple[float, str]:
    target = profile.min_salary
    if not target:
        return 0.5, "no salary floor set"
    if job.salary_max is None:
        return 0.5, "salary not published"
    if job.salary_max >= target:
        return 1.0, f"pays up to {job.salary_max:,} {job.salary_currency}".strip()
    ratio = job.salary_max / target
    return max(0.0, ratio * 0.6), f"tops out at {job.salary_max:,} {job.salary_currency}, below your {target:,} floor".strip()


def _seniority_gap(profile: Profile, job: Job) -> str | None:
    target = SENIORITY_LADDERS.get((profile.seniority or "").lower())
    if target is None:
        return None
    title = (job.title or "").lower()
    for label, level in SENIORITY_LADDERS.items():
        if label in title and level >= target + 2:
            return f"the title reads {label}, above your {profile.seniority} target"
    return None


def score_job(profile: Profile, retrieved: RetrievedJob, now: datetime | None = None) -> ScoredJob:
    now = now or datetime.now(timezone.utc)
    job = retrieved.job

    similarity = semantic_similarity(retrieved.vector_distance)
    factors = [
        Factor("semantic", WEIGHTS["semantic"] * similarity, f"semantic similarity {similarity:.2f}"),
        Factor("keyword", WEIGHTS["keyword"] * retrieved.keyword_score, f"keyword match {retrieved.keyword_score:.2f}"),
    ]

    matched, missing = _skill_hits(profile, job)
    total = len(matched) + len(missing)
    skill_ratio = (len(matched) / total) if total else 0.0
    skill_detail = (
        f"{len(matched)}/{total} of your skills named in the posting"
        if total
        else "no skills on your profile yet"
    )
    factors.append(Factor("skills", WEIGHTS["skills"] * skill_ratio, skill_detail))

    location_score, location_detail = _location_factor(profile, job)
    factors.append(Factor("location", WEIGHTS["location"] * location_score, location_detail))

    recency_score, recency_detail = _recency_factor(job, now)
    factors.append(Factor("recency", WEIGHTS["recency"] * recency_score, recency_detail))

    salary_score, salary_detail = _salary_factor(profile, job)
    factors.append(Factor("salary", WEIGHTS["salary"] * salary_score, salary_detail))

    gaps: list[str] = []
    if missing:
        gaps.append("does not mention " + ", ".join(missing[:4]))
    if profile.min_salary and job.salary_max is not None and job.salary_max < profile.min_salary:
        gaps.append(f"salary below your floor of {profile.min_salary:,} {job.salary_currency}".strip())
    if location_score <= 0.2:
        gaps.append(f"based in {job.location}")
    seniority_gap = _seniority_gap(profile, job)
    if seniority_gap:
        gaps.append(seniority_gap)

    score = sum(f.contribution for f in factors)
    return ScoredJob(
        job=job,
        score=score,
        semantic_similarity=round(similarity, 4),
        factors=factors,
        gaps=gaps,
    )
