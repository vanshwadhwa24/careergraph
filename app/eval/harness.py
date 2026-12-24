"""Compare retrieval configurations on the judged set.

Four configurations, in the order a reader should meet them:

- `keyword`      full-text only
- `vector`       embeddings only
- `hybrid_rrf`   both arms fused with reciprocal rank fusion
- `hybrid_ranked` the same candidates, ordered by the explainable scorer

Every configuration shares the same filters and the same candidate limit, which
is the only way the comparison means anything.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from ..models import Job, User
from ..services.embeddings import Embedder
from ..services.ranking import score_job
from ..services.retrieval import HybridRetriever, SearchFilters
from ..services.search import get_or_create_profile
from .judged import JudgedQuery
from .metrics import mrr, ndcg_at_k, overlap_at_k, paired_bootstrap, precision_at_k, recall_at_k

CONFIGS = ("keyword", "vector", "hybrid_rrf", "hybrid_ranked", "hybrid_explained")


@dataclass
class ConfigResult:
    config: str
    recall_at_50: float
    ndcg_at_10: float
    precision_at_10: float
    mrr: float
    queries: int


def ranked_ids(
    session: Session,
    embedder: Embedder,
    query: str,
    config: str,
    limit: int = 50,
    user: User | None = None,
    profile=None,
) -> list:
    retriever = HybridRetriever(session, embedder, candidates=max(limit, 50))
    filters = SearchFilters()
    if config == "keyword":
        return [job.id for job, _ in retriever.keyword_candidates(query, filters)[:limit]]
    if config == "vector":
        return [job.id for job, _ in retriever.vector_candidates(query, filters)[:limit]]

    retrieved = retriever.search(query, filters=filters, limit=limit)
    if config in {"hybrid_rrf", "hybrid_explained"}:
        # hybrid_explained is RRF's order with the factor breakdown attached to
        # each result and no reordering: the factors explain, they do not rank.
        return [item.job.id for item in retrieved]

    if profile is None and user is not None:
        profile = get_or_create_profile(session, user)
    if profile is None:
        return [item.job.id for item in retrieved]
    scored = [score_job(profile, item) for item in retrieved]
    scored.sort(key=lambda item: item.score, reverse=True)
    return [item.job.id for item in scored]


def evaluate(
    session: Session,
    embedder: Embedder,
    judged: list[JudgedQuery],
    *,
    config: str,
    limit: int = 50,
    user: User | None = None,
    profile=None,
) -> ConfigResult:
    recalls, ndcgs, precisions, reciprocal = [], [], [], []
    for item in judged:
        ranked = ranked_ids(session, embedder, item.query, config, limit=limit, user=user, profile=profile)
        recalls.append(recall_at_k(ranked, item.relevant, 50))
        ndcgs.append(ndcg_at_k(ranked, item.grades, 10))
        precisions.append(precision_at_k(ranked, item.relevant, 10))
        reciprocal.append(mrr(ranked, item.relevant))

    def average(values):
        return round(sum(values) / len(values), 4) if values else 0.0

    return ConfigResult(
        config=config,
        recall_at_50=average(recalls),
        ndcg_at_10=average(ndcgs),
        precision_at_10=average(precisions),
        mrr=average(reciprocal),
        queries=len(judged),
    )


def compare(
    session: Session,
    embedder: Embedder,
    judged: list[JudgedQuery],
    *,
    limit: int = 50,
    user: User | None = None,
    profile=None,
) -> list[ConfigResult]:
    return [
        evaluate(session, embedder, judged, config=config, limit=limit, user=user, profile=profile)
        for config in CONFIGS
    ]


def per_query_ndcg(
    session: Session, embedder: Embedder, judged: list[JudgedQuery], *, config: str, limit: int = 50, profile=None
) -> list[float]:
    return [
        ndcg_at_k(
            ranked_ids(session, embedder, item.query, config, limit=limit, profile=profile),
            item.grades,
            10,
        )
        for item in judged
    ]


def compare_with_intervals(
    session: Session,
    embedder: Embedder,
    judged: list[JudgedQuery],
    *,
    baseline: str = "keyword",
    limit: int = 50,
    profile=None,
    iterations: int = 1000,
) -> list[dict]:
    """NDCG@10 per config, and the paired difference against the baseline.

    A win is only a win when the interval excludes zero; the table prints the
    interval so a reader can see that for themselves.
    """
    scores = {
        config: per_query_ndcg(session, embedder, judged, config=config, limit=limit, profile=profile)
        for config in CONFIGS
    }
    rows = []
    for config in CONFIGS:
        mean_score = round(sum(scores[config]) / len(scores[config]), 4) if scores[config] else 0.0
        if config == baseline:
            rows.append({"config": config, "ndcg_at_10": mean_score, "delta": 0.0, "ci_low": 0.0, "ci_high": 0.0})
            continue
        delta, low, high = paired_bootstrap(scores[config], scores[baseline], iterations=iterations)
        rows.append(
            {"config": config, "ndcg_at_10": mean_score, "delta": delta, "ci_low": low, "ci_high": high}
        )
    return rows


def arm_overlap(
    session: Session, embedder: Embedder, judged: list[JudgedQuery], *, k: int = 20
) -> float:
    """How much the keyword and vector arms agree, before fusing them.

    If the two lists are near-identical, RRF is decoration and the plan should
    say so rather than keep it.
    """
    overlaps = []
    for item in judged:
        keyword = ranked_ids(session, embedder, item.query, "keyword", limit=k)
        vector = ranked_ids(session, embedder, item.query, "vector", limit=k)
        overlaps.append(overlap_at_k(keyword, vector, k))
    return round(sum(overlaps) / len(overlaps), 4) if overlaps else 0.0


def live_corpus(session: Session, limit: int = 500) -> list[dict]:
    rows = (
        session.query(Job)
        .filter(Job.merged_into_id.is_(None), Job.status == "active")
        .order_by(Job.company, Job.title)
        .limit(limit)
        .all()
    )
    return [
        {
            "id": str(job.id),
            "title": job.title,
            "company": job.company,
            "location": job.location,
            "locations": list(job.locations or []),
            "source": job.source,
            "url": job.url,
            "salary_min": job.salary_min,
            "salary_max": job.salary_max,
            "salary_currency": job.salary_currency,
            "description": (job.description or "")[:4000],
        }
        for job in rows
    ]


def rankings_for(
    session: Session, embedder: Embedder, judged: list[JudgedQuery], *, limit: int = 50, profile=None
) -> dict[str, dict[str, list[str]]]:
    """Every configuration's ranked ids, per query, ready to freeze."""
    rankings: dict[str, dict[str, list[str]]] = {config: {} for config in CONFIGS}
    for item in judged:
        for config in CONFIGS:
            rankings[config][item.query_id] = [
                str(job_id) for job_id in ranked_ids(session, embedder, item.query, config, limit=limit, profile=profile)
            ]
    return rankings
