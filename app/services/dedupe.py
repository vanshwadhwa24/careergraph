"""Cross-source duplicate detection, audited merges and unmerges.

Three levels, each catching a different failure:

1. Exact identity within a source is the unique constraint on
   `(source, external_id)`, so a re-fetch never makes a new row.
2. Exact identity across sources is a shared canonical URL or a shared content
   hash. Identical boilerplate alone is not proof, so the hash only proposes a
   pair when the company also blocks together.
3. Near duplicates block on the normalised company (a generated column) and
   compare the title and the description. Titles are compared as trigram sets,
   descriptions as five-word shingles; the combined score is what a merge
   threshold is set against.

A pair whose seniority markers disagree ("Senior Software Engineer" against
"Software Engineer II") is never merged automatically. Those are different
jobs, and collapsing them to lower a duplicate rate would hide real postings.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import median

from sqlalchemy import and_, or_, select, text
from sqlalchemy.orm import Session, aliased

from ..models import Job, JobDuplicate

# The title carries most of the decision: two feeds describing the same job
# nearly always publish the same title, and a paraphrase is common in the body.
# The description is the tie-breaker, so a pair with a similar title and a
# word-for-word body is merged and a pair with a similar title and an unrelated
# body is left for review.
TITLE_WEIGHT = 0.75
DESCRIPTION_WEIGHT = 0.25

# What the labelled sample in tests/fixtures/dedupe_pairs.json supports. See
# `python -m scripts.dedupe --calibrate` for the precision and recall at each
# threshold before moving these.
DEFAULT_TITLE_THRESHOLD = 0.8
DEFAULT_APPLY_THRESHOLD = 0.72

SHINGLE_SIZE = 5

INTERN_MARKERS = {"intern", "internship", "trainee", "apprentice", "fresher"}
JUNIOR_MARKERS = {"junior", "jr", "entry", "graduate", "grad", "associate"}
SENIOR_MARKERS = {"senior", "sr", "lead", "staff", "principal", "head", "chief"}
NUMERALS = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5"}

WORD_RE = re.compile(r"[a-z0-9]+")


class DuplicateError(ValueError):
    """A merge or unmerge that would leave the corpus in an inconsistent state."""


# --- text comparison ----------------------------------------------------


def normalise(value: str) -> str:
    """Mirror of the generated title_norm/company_norm columns.

    Needed for scoring pairs before they exist as rows (the labelled sample)
    and for tests. The database remains the source of truth for stored rows.
    """
    words = WORD_RE.findall((value or "").lower())
    return " ".join(words)


def trigrams(value: str) -> set[str]:
    padded = f"  {normalise(value)} "
    return {padded[index : index + 3] for index in range(len(padded) - 2)}


def token_containment(left: str, right: str) -> float:
    """How much of the shorter title the longer one contains.

    Job titles are short and feeds add qualifiers ("(Python)", "- Automation",
    "(Analytics)"), which a symmetric measure punishes twice. Containment asks
    the question that matters: is every word of the shorter title in the other.
    """
    left_words, right_words = set(normalise(left).split()), set(normalise(right).split())
    if not left_words or not right_words:
        return 0.0
    return len(left_words & right_words) / min(len(left_words), len(right_words))


def title_similarity(left: str, right: str) -> float:
    """Containment with a trigram blend, so word order still counts a little."""
    left_grams, right_grams = trigrams(left), trigrams(right)
    gram_score = (
        len(left_grams & right_grams) / len(left_grams | right_grams)
        if left_grams and right_grams
        else 0.0
    )
    return round(0.7 * token_containment(left, right) + 0.3 * gram_score, 4)


def shingles(value: str, size: int = SHINGLE_SIZE) -> set[str]:
    words = normalise(value).split()
    if len(words) < size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[index : index + size]) for index in range(len(words) - size + 1)}


def description_similarity(left: str, right: str) -> float:
    left_shingles, right_shingles = shingles(left), shingles(right)
    if not left_shingles or not right_shingles:
        return 0.0
    return len(left_shingles & right_shingles) / len(left_shingles | right_shingles)


def seniority_signature(title: str) -> tuple[str, ...]:
    """The seniority markers in a title, normalised to one vocabulary.

    "Sr. Engineer" and "Senior Engineer" share a signature; "Engineer II" and
    "Engineer III" do not, and neither does "Engineer" against "Senior
    Engineer".
    """
    markers: set[str] = set()
    for word in WORD_RE.findall((title or "").lower()):
        if word in INTERN_MARKERS:
            markers.add("intern")
        elif word in JUNIOR_MARKERS:
            markers.add("junior")
        elif word in SENIOR_MARKERS:
            markers.add("senior")
        elif word in NUMERALS:
            markers.add(f"level{NUMERALS[word]}")
        elif word.isdigit() and 1 <= int(word) <= 5:
            markers.add(f"level{word}")
    return tuple(sorted(markers))


def score_pair(
    *,
    left_title: str,
    left_description: str,
    right_title: str,
    right_description: str,
) -> tuple[float, float, float, bool]:
    """(combined, title, description, seniority_mismatch) for two postings."""
    title = title_similarity(left_title, right_title)
    description = description_similarity(left_description, right_description)
    combined = TITLE_WEIGHT * title + DESCRIPTION_WEIGHT * description
    mismatch = seniority_signature(left_title) != seniority_signature(right_title)
    return round(combined, 4), round(title, 4), round(description, 4), mismatch


# --- candidates ---------------------------------------------------------


@dataclass
class Candidate:
    loser: Job
    winner: Job
    method: str
    score: float
    title_similarity: float
    description_similarity: float
    seniority_mismatch: bool
    reason: str


def _pair_key(left: Job, right: Job) -> tuple[uuid.UUID, uuid.UUID]:
    return (left.id, right.id) if str(left.id) < str(right.id) else (right.id, left.id)


def richer(left: Job, right: Job) -> tuple[Job, Job]:
    """(winner, loser): the record that keeps the most information wins."""
    def weight(job: Job) -> tuple[int, int, int, int]:
        return (
            1 if job.salary_min is not None else 0,
            len(job.description or ""),
            len(job.tags or []),
            -int(job.first_seen_at.timestamp()) if job.first_seen_at else 0,
        )

    return (left, right) if weight(left) >= weight(right) else (right, left)


def find_candidates(
    session: Session,
    *,
    title_threshold: float = DEFAULT_TITLE_THRESHOLD,
    limit: int = 200,
    source: str | None = None,
) -> list[Candidate]:
    """Pairs worth looking at, best score first. Read-only."""
    found: dict[tuple[uuid.UUID, uuid.UUID], Candidate] = {}

    live = and_(Job.merged_into_id.is_(None), Job.status != "closed")

    # 1. A shared canonical URL across sources is the same posting.
    url_pairs = session.execute(
        select(Job)
        .where(live, Job.url != "")
        .order_by(Job.url)
    ).scalars().all()
    by_url: dict[str, list[Job]] = {}
    for job in url_pairs:
        by_url.setdefault(job.url.strip(), []).append(job)
    for jobs in by_url.values():
        if len(jobs) < 2:
            continue
        for index, left in enumerate(jobs):
            for right in jobs[index + 1 :]:
                if left.source == right.source:
                    continue
                # A shared URL is only identity when the employer agrees too: a
                # generic careers link is not a requisition ID.
                if left.company_norm != right.company_norm:
                    continue
                if source and source not in (left.source, right.source):
                    continue
                winner, loser = richer(left, right)
                key = _pair_key(left, right)
                found[key] = Candidate(
                    loser=loser,
                    winner=winner,
                    method="canonical_url",
                    score=1.0,
                    title_similarity=title_similarity(left.title, right.title),
                    description_similarity=description_similarity(left.description, right.description),
                    seniority_mismatch=seniority_signature(left.title) != seniority_signature(right.title),
                    reason=f"same canonical URL {left.url}",
                )

    # 2. A shared content hash across sources, with the company agreeing.
    hash_rows = session.execute(
        select(Job.id, Job.content_hash).where(live, Job.content_hash != "")
    ).all()
    by_hash: dict[str, list[uuid.UUID]] = {}
    for job_id, content_hash in hash_rows:
        by_hash.setdefault(content_hash, []).append(job_id)
    for ids in by_hash.values():
        if len(ids) < 2:
            continue
        jobs = [session.get(Job, job_id) for job_id in ids]
        jobs = [job for job in jobs if job is not None]
        for index, left in enumerate(jobs):
            for right in jobs[index + 1 :]:
                if left.source == right.source or left.company_norm != right.company_norm:
                    continue
                winner, loser = richer(left, right)
                found[_pair_key(left, right)] = Candidate(
                    loser=loser,
                    winner=winner,
                    method="content_hash",
                    score=1.0,
                    title_similarity=title_similarity(left.title, right.title),
                    description_similarity=description_similarity(left.description, right.description),
                    seniority_mismatch=seniority_signature(left.title) != seniority_signature(right.title),
                    reason="identical content hash and company",
                )

    # 3. Near duplicates: block on the normalised company and a trigram match
    #    on the title, both served by the pg_trgm GIN index. The pair list is
    #    what the index returns; scoring happens below, in the same code the
    #    calibration measures.
    session.execute(text("SET LOCAL pg_trgm.similarity_threshold = 0.2"))
    left, right = aliased(Job), aliased(Job)
    blocked = session.execute(
        select(left.id, right.id)
        .select_from(left)
        .join(right, and_(left.id < right.id, left.company_norm == right.company_norm))
        .where(
            left.company_norm != "",
            left.merged_into_id.is_(None),
            right.merged_into_id.is_(None),
            left.status != "closed",
            right.status != "closed",
            or_(
                left.title_norm.op("%")(right.title_norm),
                left.title_norm.like(right.title_norm + "%"),
                right.title_norm.like(left.title_norm + "%"),
            ),
        )
        .limit(max(limit * 8, 200))
    ).all()

    blocked_jobs: dict[uuid.UUID, Job] = {}
    for left_id, right_id in blocked:
        for job_id in (left_id, right_id):
            if job_id not in blocked_jobs:
                blocked_jobs[job_id] = session.get(Job, job_id)

    for left_id, right_id in blocked:
        left_job, right_job = blocked_jobs.get(left_id), blocked_jobs.get(right_id)
        if left_job is None or right_job is None:
            continue
        key = _pair_key(left_job, right_job)
        if key in found:
            continue
        combined, title, description, mismatch = score_pair(
            left_title=left_job.title,
            left_description=left_job.description,
            right_title=right_job.title,
            right_description=right_job.description,
        )
        if title < title_threshold:
            continue
        winner, loser = richer(left_job, right_job)
        found[key] = Candidate(
            loser=loser,
            winner=winner,
            method="trigram",
            score=combined,
            title_similarity=title,
            description_similarity=description,
            seniority_mismatch=mismatch,
            reason=(
                f"same company, titles {title:.2f} similar and descriptions {description:.2f} similar"
                + ("; seniority markers differ, so this is review-only" if mismatch else "")
            ),
        )

    candidates = sorted(found.values(), key=lambda candidate: candidate.score, reverse=True)
    return candidates[:limit]


# --- merge and unmerge --------------------------------------------------

# Fields a merge may copy from the loser into the winner, and therefore the
# fields unmerge has to put back.
ENRICHED_FIELDS = (
    "description",
    "salary_min",
    "salary_max",
    "salary_currency",
    "tags",
    "tags_text",
    "location",
    "locations",
    "posted_at",
)


def _snapshot(job: Job) -> dict:
    snapshot = {}
    for name in ENRICHED_FIELDS:
        value = getattr(job, name)
        snapshot[name] = value.isoformat() if isinstance(value, datetime) else value
    return snapshot


def merge_jobs(
    session: Session,
    *,
    loser: Job,
    winner: Job,
    method: str,
    score: float,
    actor: str,
    reason: str = "",
) -> JobDuplicate:
    """Point the loser at the winner, enriching the winner first.

    Nothing is deleted and no identity is rewritten: the loser keeps its
    source, external_id and content hash, so re-ingesting it later matches the
    same row instead of creating a new one.
    """
    if loser.id == winner.id:
        raise DuplicateError("cannot merge a job into itself")
    if loser.merged_into_id is not None:
        raise DuplicateError(f"job {loser.id} is already merged into {loser.merged_into_id}")
    if winner.merged_into_id is not None:
        raise DuplicateError(f"job {winner.id} is itself merged into {winner.merged_into_id}")

    duplicate = JobDuplicate(
        loser_job_id=loser.id,
        winner_job_id=winner.id,
        method=method,
        score=score,
        reason=reason or method,
        actor=actor,
        winner_before=_snapshot(winner),
    )

    if len(loser.description or "") > len(winner.description or ""):
        winner.description = loser.description
    if winner.salary_min is None and loser.salary_min is not None:
        winner.salary_min = loser.salary_min
        winner.salary_max = loser.salary_max
        winner.salary_currency = loser.salary_currency
    if loser.tags:
        merged_tags = list(dict.fromkeys([*(winner.tags or []), *loser.tags]))
        if merged_tags != list(winner.tags or []):
            winner.tags = merged_tags
            winner.tags_text = " ".join(merged_tags)
    if not winner.location and loser.location:
        winner.location = loser.location
    # Locations are a union, never a choice: dropping the territories the loser
    # carried would hide a posting a user can actually apply to.
    merged_locations = list(dict.fromkeys([*(winner.locations or []), *(loser.locations or [])]))
    if merged_locations != list(winner.locations or []):
        winner.locations = merged_locations
    if winner.posted_at is None and loser.posted_at is not None:
        winner.posted_at = loser.posted_at

    # The vector is deliberately left alone: it is rebuilt from the enriched
    # text the next time the winner is ingested or re-embedded. Re-embedding
    # here would make an unmerge lossy.
    loser.merged_into_id = winner.id
    session.add(duplicate)
    session.flush()
    return duplicate


def unmerge(session: Session, duplicate: JobDuplicate) -> Job:
    """Undo a merge exactly: clear the pointer and restore the winner's fields."""
    if duplicate.reverted_at is not None:
        raise DuplicateError(f"duplicate {duplicate.id} is already reverted")

    loser = session.get(Job, duplicate.loser_job_id)
    winner = session.get(Job, duplicate.winner_job_id)
    if loser is None or winner is None:
        raise DuplicateError("merge references a job that no longer exists")

    for name, value in (duplicate.winner_before or {}).items():
        if name not in ENRICHED_FIELDS:
            continue
        if name == "posted_at" and isinstance(value, str):
            value = datetime.fromisoformat(value)
        setattr(winner, name, value)

    loser.merged_into_id = None
    duplicate.reverted_at = datetime.now(timezone.utc)
    session.flush()
    return loser


def duplicates_for(session: Session, job_id: uuid.UUID) -> list[JobDuplicate]:
    return list(
        session.scalars(
            select(JobDuplicate)
            .where(or_(JobDuplicate.loser_job_id == job_id, JobDuplicate.winner_job_id == job_id))
            .order_by(JobDuplicate.created_at)
        )
    )


def duplicate_rate(session: Session) -> dict:
    """How much of the live corpus is a merge, which is the number M3 is judged on."""
    live = session.execute(select(Job.id).where(Job.status != "closed")).all()
    merged = session.execute(select(Job.id).where(Job.merged_into_id.isnot(None))).all()
    live_count = len(live)
    merged_count = len(merged)
    return {
        "live_jobs": live_count,
        "merged_jobs": merged_count,
        "duplicate_rate": round(merged_count / live_count, 4) if live_count else 0.0,
    }


def calibration_report(
    pairs: list[dict],
    *,
    title_threshold: float = DEFAULT_TITLE_THRESHOLD,
    thresholds: tuple[float, ...] = (0.6, 0.65, 0.7, 0.72, 0.75, 0.8, 0.85, 0.9),
    split: str | None = None,
) -> list[dict]:
    """Precision and recall of the score at several merge thresholds.

    `pairs` is the labelled sample: dicts with title/description on each side,
    a boolean `duplicate` and optionally a `split` of "fit" or "holdout". A
    pair the title gate rejects counts as a negative, which is what the gate
    does in production.

    Thresholds are chosen on the fit split and reported on the holdout split.
    Scoring both on the same pairs measures the fit, not the method.
    """
    scored = []
    for pair in pairs:
        if split is not None and pair.get("split", "fit") != split:
            continue
        combined, title, description, mismatch = score_pair(
            left_title=pair["left_title"],
            left_description=pair["left_description"],
            right_title=pair["right_title"],
            right_description=pair["right_description"],
        )
        scored.append(
            {
                "label": bool(pair["duplicate"]),
                "score": combined,
                "gated": title < title_threshold,
                "mismatch": mismatch,
            }
        )

    positives = sum(1 for item in scored if item["label"])
    rows = []
    for threshold in thresholds:
        def merged(item: dict) -> bool:
            # Exactly the production rule: past the title gate, no seniority
            # disagreement, and over the threshold.
            return not item["gated"] and not item["mismatch"] and item["score"] >= threshold

        true_positive = sum(1 for item in scored if item["label"] and merged(item))
        false_positive = sum(1 for item in scored if not item["label"] and merged(item))
        rows.append(
            {
                "threshold": threshold,
                "precision": round(true_positive / (true_positive + false_positive), 3)
                if (true_positive + false_positive)
                else 1.0,
                "recall": round(true_positive / positives, 3) if positives else 0.0,
                "true_positives": true_positive,
                "false_positives": false_positive,
                "positives": positives,
            }
        )
    return rows
