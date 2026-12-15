"""Job ingestion from Remotive's public API.

Remotive publishes an open JSON feed at https://remotive.com/api/remote-jobs.
We store the listing plus a link back to it, and re-running the pipeline is
idempotent: rows are matched on (source, external_id) and a content hash skips
unchanged postings.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..models import Job
from .embeddings import Embedder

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

    return NormalizedJob(
        source="remotive",
        external_id=str(raw.get("id")),
        title=(raw.get("title") or "").strip()[:300],
        company=(raw.get("company_name") or "").strip()[:200],
        location=location[:200],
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


def upsert_jobs(session: Session, jobs: list[NormalizedJob], embedder: Embedder) -> IngestStats:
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
                )
            )
            stats.inserted += 1
            continue

        if row.content_hash == normalized.content_hash:
            stats.skipped += 1
            continue

        row.title = normalized.title
        row.company = normalized.company
        row.location = normalized.location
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


def run_ingest(session: Session, embedder: Embedder, limit: int = 100, client: httpx.Client | None = None) -> IngestStats:
    raw_jobs = fetch_remotive(limit=limit, client=client)
    normalized = [normalize_remotive(raw) for raw in raw_jobs if raw.get("id") is not None]
    return upsert_jobs(session, normalized, embedder)
