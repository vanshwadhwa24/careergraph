"""Job ingestion from Remotive's public API.

Remotive publishes an open JSON feed at https://remotive.com/api/remote-jobs.
We store the listing plus a link back to it, and re-running the pipeline is
idempotent: rows are matched on (source, external_id) and a content hash skips
unchanged postings.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import IngestionRun, Job
from .embeddings import Embedder
from .lifecycle import LifecycleOutcome, apply_lifecycle

JOBICY_BASE_URL = "https://jobicy.com/api/v2/remote-jobs"

# Where an employer will hire is often only in the title: one requisition
# posted once per US state, "| Wyoming" and "| Guam" on the end, while the
# feed's own geo field says "USA" for all of them. The territories are parsed
# out of the title into locations, because a merge that keeps one state and
# drops eight is data loss wearing the costume of a dedupe win.
US_STATES = {
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut", "delaware",
    "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa", "kansas", "kentucky",
    "louisiana", "maine", "maryland", "massachusetts", "michigan", "minnesota", "mississippi",
    "missouri", "montana", "nebraska", "nevada", "new hampshire", "new jersey", "new mexico",
    "new york", "north carolina", "north dakota", "ohio", "oklahoma", "oregon", "pennsylvania",
    "rhode island", "south carolina", "south dakota", "tennessee", "texas", "utah", "vermont",
    "virginia", "washington", "west virginia", "wisconsin", "wyoming", "district of columbia",
    "puerto rico", "guam", "american samoa", "u.s. virgin islands", "us virgin islands",
    "virgin islands", "northern mariana islands", "commonwealth of the northern mariana islands",
}

_TAIL_RE = re.compile(
    r"^(?P<head>.*?)\s*(?P<sep>[|\u2013\u2014]|\s-\s|,)\s*(?P<tail>[^|\u2013\u2014,]+?)\s*$"
)


def parse_locations(title: str, fallback: str = "") -> tuple[str, list[str]]:
    """Pull trailing place segments out of a title, keeping the rest verbatim.

    Only whole trailing segments that name a US state or territory are taken,
    so a role that mentions a place mid-title is left alone and an unrecognised
    tail ("- AU") stays in the title: guessing a place is worse than leaving it.
    """
    places: list[str] = []
    working = (title or "").strip()
    while True:
        match = _TAIL_RE.match(working)
        if not match:
            break
        tail = match.group("tail").strip()
        if tail.lower() not in US_STATES:
            break
        places.insert(0, tail)
        working = match.group("head").strip()

    if not places and fallback:
        places = [fallback]
    return working or title, list(dict.fromkeys(places))



CURRENCY_SYMBOLS = {"$": "USD", "₹": "INR", "€": "EUR", "£": "GBP", "¥": "JPY"}
CURRENCY_CODES = ("USD", "INR", "EUR", "GBP", "CAD", "AUD", "SGD", "JPY")

NUMBER_RE = re.compile(r"(\d[\d,\.]*)\s*([kK])?")


@dataclass
class NormalizedJob:
    source: str
    external_id: str
    title: str
    company: str
    location: str
    remote: bool
    employment_type: str
    category: str
    salary_min: int | None
    salary_max: int | None
    salary_currency: str
    description: str
    tags: list[str]
    url: str
    posted_at: datetime | None
    content_hash: str
    locations: list[str] = field(default_factory=list)

    def embedding_text(self) -> str:
        return " ".join(
            [
                self.title,
                self.company,
                self.category,
                " ".join(self.tags),
                self.description[:2000],
            ]
        ).strip()


@dataclass
class IngestStats:
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    reopened: int = 0
    run_id: uuid.UUID | None = None
    lifecycle: LifecycleOutcome | None = None


def parse_salary(text: str | None) -> tuple[int | None, int | None, str]:
    """Best-effort parse of a free-text salary string.

    Handles "$70k - $90k", "60,000 - 80,000 USD", "₹15,00,000", "Up to €55.000".
    Returns (min, max, currency). Anything unparsable returns (None, None, "").
    """
    if not text:
        return None, None, ""
    cleaned = text.replace("\u00a0", " ")
    currency = ""
    for symbol, code in CURRENCY_SYMBOLS.items():
        if symbol in cleaned:
            currency = code
            break
    if not currency:
        for code in CURRENCY_CODES:
            if code in cleaned.upper():
                currency = code
                break

    # Hourly and monthly figures are not comparable with an annual floor, so
    # they are recorded as "not published" rather than guessed at.
    if re.search(r"(per\s+(hour|month|week|day)|/\s*(hour|hr|month|mo|week|day))\b", cleaned, re.IGNORECASE):
        return None, None, currency

    amounts: list[int] = []
    for raw, suffix in NUMBER_RE.findall(cleaned):
        digits = raw.rstrip(".")
        if re.search(r",\d(?!\d)", digits):
            # A one-digit group after a comma ("35,3k") is malformed, not a
            # thousands separator. Leave the whole field unpublished.
            return None, None, currency
        if "." in digits and "," not in digits:
            # 70.000 style thousands separators vs 70.5 decimals: treat one
            # dot followed by exactly three digits as a separator.
            head, _, tail = digits.partition(".")
            digits = head + tail if len(tail) == 3 else digits.replace(".", "")
        digits = digits.replace(",", "")
        try:
            value = int(float(digits))
        except ValueError:
            continue
        if suffix:
            value *= 1000
        if value >= 1000:
            amounts.append(value)

    if not amounts:
        return None, None, currency
    if len(amounts) == 1:
        return amounts[0], amounts[0], currency
    low, high = min(amounts), max(amounts)
    if high / low > 10:
        # Malformed source strings ("$35,3k- $52k") are better left empty than
        # turned into a range that would distort ranking.
        return None, None, currency
    return low, high, currency


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def normalize_remotive(raw: dict) -> NormalizedJob:
    tags = [str(tag).strip() for tag in (raw.get("tags") or []) if str(tag).strip()]
    location = (raw.get("candidate_required_location") or "").strip()
    job_type = (raw.get("job_type") or "").strip()
    description = (raw.get("description") or "").strip()
    salary_min, salary_max, currency = parse_salary(raw.get("salary"))
    # Remotive only lists remote roles; keep the flag explicit anyway so a
    # second source can set it from the posting itself.
    remote = True

    content_hash = hashlib.sha256(
        "|".join(
            [
                str(raw.get("title") or ""),
                str(raw.get("company_name") or ""),
                description,
                ",".join(tags),
                str(raw.get("salary") or ""),
            ]
        ).encode()
    ).hexdigest()

    title, places = parse_locations((raw.get("title") or "").strip(), location)
    # The hash covers what we store, so a title cleaned of its state suffix is
    # a change the next run notices.
    content_hash = hashlib.sha256(
        "|".join(
            [
                title,
                str(raw.get("company_name") or ""),
                description,
                ",".join(tags),
                str(raw.get("salary") or ""),
                ",".join(places),
            ]
        ).encode()
    ).hexdigest()

    return NormalizedJob(
        source="remotive",
        external_id=str(raw.get("id")),
        title=title[:300],
        company=(raw.get("company_name") or "").strip()[:200],
        location=location[:200],
        locations=[place[:200] for place in places],
        remote=remote,
        employment_type=job_type[:64],
        category=(raw.get("category") or "").strip()[:120],
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=currency,
        description=description,
        tags=tags,
        url=(raw.get("url") or "").strip(),
        posted_at=_parse_date(raw.get("publication_date")),
        content_hash=content_hash,
    )


def _list_value(value) -> list[str]:
    """Jobicy publishes the same field as a list or as "['Full-Time']"."""
    if not value:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    cleaned = str(value).strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return [item.strip().strip("'\"") for item in cleaned.split(",") if item.strip().strip("'\"")]


def normalize_jobicy(raw: dict) -> NormalizedJob:
    """Map a Jobicy posting onto the canonical fields.

    Jobicy only lists remote roles, so `remote` is always true and the geo
    string is where the employer will hire, which is the location filter's job.
    """
    tags = _list_value(raw.get("jobIndustry")) + _list_value(raw.get("jobType"))
    description = (raw.get("jobDescription") or "").strip()
    period = (raw.get("salaryPeriod") or "").strip().lower()
    salary_min: int | None = None
    salary_max: int | None = None
    currency = (raw.get("salaryCurrency") or "").strip()

    def _amount(value) -> int | None:
        try:
            number = int(float(value))
        except (TypeError, ValueError):
            return None
        return number if number >= 1000 else None

    # Only annual figures are comparable with a salary floor, the same rule the
    # Remotive normaliser applies to hourly and monthly postings.
    if period in {"yearly", "annual", "annually", ""}:
        salary_min = _amount(raw.get("salaryMin"))
        salary_max = _amount(raw.get("salaryMax"))

    content_hash = hashlib.sha256(
        "|".join(
            [
                str(raw.get("jobTitle") or ""),
                str(raw.get("companyName") or ""),
                description,
                str(raw.get("salaryMin") or ""),
                str(raw.get("salaryMax") or ""),
            ]
        ).encode()
    ).hexdigest()

    title, places = parse_locations(
        (raw.get("jobTitle") or "").strip(), (raw.get("jobGeo") or "").strip()
    )
    content_hash = hashlib.sha256(
        "|".join(
            [
                title,
                str(raw.get("companyName") or ""),
                description,
                str(raw.get("salaryMin") or ""),
                str(raw.get("salaryMax") or ""),
                ",".join(places),
            ]
        ).encode()
    ).hexdigest()

    return NormalizedJob(
        source="jobicy",
        external_id=str(raw.get("id")),
        title=title[:300],
        company=(raw.get("companyName") or "").strip()[:200],
        location=(raw.get("jobGeo") or "").strip()[:200],
        locations=[place[:200] for place in places],
        remote=True,
        employment_type=(", ".join(_list_value(raw.get("jobType"))) or "").lower()[:64],
        category=(", ".join(_list_value(raw.get("jobIndustry"))))[:120],
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=currency,
        description=description,
        tags=tags,
        url=(raw.get("url") or "").strip(),
        posted_at=_parse_date(raw.get("pubDate")),
        content_hash=content_hash,
    )


def fetch_jobicy(limit: int = 50, base_url: str | None = None, client: httpx.Client | None = None) -> list[dict]:
    """Jobicy's public JSON feed. It pages by `count` only, capped at 50."""
    settings = get_settings()
    url = base_url or settings.jobicy_base_url
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        response = client.get(url, params={"count": max(1, min(limit, 50))})
        response.raise_for_status()
        payload = response.json()
    finally:
        if owns_client:
            client.close()
    return payload.get("jobs", [])


def fetch_remotive(limit: int = 100, base_url: str | None = None, client: httpx.Client | None = None) -> list[dict]:
    settings = get_settings()
    url = base_url or settings.remotive_base_url
    owns_client = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        response = client.get(url, params={"limit": limit})
        response.raise_for_status()
        payload = response.json()
    finally:
        if owns_client:
            client.close()
    return payload.get("jobs", [])


def upsert_jobs(
    session: Session,
    jobs: list[NormalizedJob],
    embedder: Embedder,
    *,
    now: datetime | None = None,
) -> IngestStats:
    """Insert or refresh postings, and mark the ones we saw as seen.

    A job that comes back after being closed is reopened here, immediately:
    waiting for the next full run would leave a live posting hidden behind a
    status nobody could explain.
    """
    now = now or datetime.now(timezone.utc)
    stats = IngestStats(fetched=len(jobs))
    if not jobs:
        return stats

    vectors = embedder.embed([job.embedding_text() for job in jobs])
    existing = {
        (job.source, job.external_id): job
        for job in session.scalars(
            select(Job).where(
                Job.source.in_({j.source for j in jobs}),
                Job.external_id.in_({j.external_id for j in jobs}),
            )
        )
    }

    for normalized, vector in zip(jobs, vectors):
        row = existing.get((normalized.source, normalized.external_id))
        if row is None:
            session.add(
                Job(
                    source=normalized.source,
                    external_id=normalized.external_id,
                    title=normalized.title,
                    company=normalized.company,
                    location=normalized.location,
                    locations=normalized.locations or ([normalized.location] if normalized.location else []),
                    remote=normalized.remote,
                    employment_type=normalized.employment_type,
                    category=normalized.category,
                    salary_min=normalized.salary_min,
                    salary_max=normalized.salary_max,
                    salary_currency=normalized.salary_currency,
                    description=normalized.description,
                    tags=normalized.tags,
                    tags_text=" ".join(normalized.tags),
                    url=normalized.url,
                    posted_at=normalized.posted_at,
                    content_hash=normalized.content_hash,
                    embedding=vector,
                    first_seen_at=now,
                    last_seen_at=now,
                )
            )
            stats.inserted += 1
            continue

        row.last_seen_at = now
        row.missed_runs = 0
        if row.status != "active":
            row.status = "active"
            row.reposted_at = now
            stats.reopened += 1

        if row.content_hash == normalized.content_hash:
            stats.skipped += 1
            continue

        row.title = normalized.title
        row.company = normalized.company
        row.location = normalized.location
        row.locations = normalized.locations or ([normalized.location] if normalized.location else [])
        row.remote = normalized.remote
        row.employment_type = normalized.employment_type
        row.category = normalized.category
        row.salary_min = normalized.salary_min
        row.salary_max = normalized.salary_max
        row.salary_currency = normalized.salary_currency
        row.description = normalized.description
        row.tags = normalized.tags
        row.tags_text = " ".join(normalized.tags)
        row.url = normalized.url
        row.posted_at = normalized.posted_at
        row.content_hash = normalized.content_hash
        row.embedding = vector
        stats.updated += 1

    session.flush()
    return stats


def run_ingest(
    session: Session,
    embedder: Embedder,
    limit: int = 100,
    client: httpx.Client | None = None,
    *,
    source: str = "remotive",
    full: bool = False,
    now: datetime | None = None,
) -> IngestStats:
    """One ingestion attempt, with its run log row and lifecycle pass.

    `full=True` means the fetch was the source's whole catalogue, which is the
    only case where a missing posting is evidence that it closed.
    """
    now = now or datetime.now(timezone.utc)
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; known: {sorted(SOURCES)}")
    feed = SOURCES[source]
    run = IngestionRun(source=source, full=full, started_at=now)
    session.add(run)
    session.flush()

    try:
        raw_jobs = feed.fetch(limit=limit, client=client)
        normalized = [
            job
            for job in (feed.normalize(raw) for raw in raw_jobs if raw.get("id") is not None)
            if job is not None
        ]
        stats = upsert_jobs(session, normalized, embedder, now=now)
    except Exception as exc:
        run.status = "failed"
        run.error_sample = f"{type(exc).__name__}: {exc}"[:500]
        run.finished_at = datetime.now(timezone.utc)
        session.flush()
        raise

    run.fetched = stats.fetched
    run.inserted = stats.inserted
    run.updated = stats.updated
    run.skipped = stats.skipped
    run.reopened = stats.reopened

    outcome = apply_lifecycle(
        session,
        source,
        {job.external_id for job in normalized},
        now=now,
        full=full,
        run=run,
    )
    run.finished_at = datetime.now(timezone.utc)
    session.flush()

    stats.run_id = run.id
    stats.lifecycle = outcome
    return stats


@dataclass(frozen=True)
class Source:
    """One job feed: how to fetch it and how to map it onto the canonical row."""

    name: str
    fetch: Callable[..., list[dict]]
    normalize: Callable[[dict], NormalizedJob | None]


SOURCES: dict[str, Source] = {
    "remotive": Source("remotive", fetch_remotive, normalize_remotive),
    "jobicy": Source("jobicy", fetch_jobicy, normalize_jobicy),
}
