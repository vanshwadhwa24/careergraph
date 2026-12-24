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
from .metrics import mrr, ndcg_at_k, overlap_at_k, precision_at_k, recall_at_k

CONFIGS = ("keyword", "vector", "hybrid_rrf", "hybrid_ranked")


@dataclass
class ConfigResult:
    config: str
    recall_at_50: float
    ndcg_at_10: float
    precision_at_10: float
    mrr: float
    queries: int


def ranked_ids(session: Session, embedder: Embedder, query: str, config: str, limit: int = 50, user: User | None = None) -> list:
    retriever = HybridRetriever(session, embedder, candidates=max(limit, 50))
    filters = SearchFilters()
    if config == "keyword":
        return [job.id for job, _ in retriever.keyword_candidates(query, filters)[:limit]]
    if config == "vector":
        return [job.id for job, _ in retriever.vector_candidates(query, filters)[:limit]]

    retrieved = retriever.search(query, filters=filters, limit=limit)
    if config == "hybrid_rrf":
        return [item.job.id for item in retrieved]

    profile = get_or_create_profile(session, user) if user else None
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
) -> ConfigResult:
    recalls, ndcgs, precisions, reciprocal = [], [], [], []
    for item in judged:
        ranked = ranked_ids(session, embedder, item.query, config, limit=limit, user=user)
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
) -> list[ConfigResult]:
    return [
        evaluate(session, embedder, judged, config=config, limit=limit, user=user)
        for config in CONFIGS
    ]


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
    rows = session.query(Job).filter(Job.merged_into_id.is_(None), Job.status == "active").limit(limit).all()
    return [{"id": str(job.id), "title": job.title, "company": job.company} for job in rows]
