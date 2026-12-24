"""A frozen evaluation snapshot: corpus, judgments and rankings in one file.

Judgments keyed by job id die the moment ingest replaces rows, and they die
silently: the harness still prints a table, the ids no longer resolve, and
nobody notices. So a run is frozen as one artefact — the corpus rows the
judgments reference, the judged queries with their grades, and the ranked ids
each configuration produced — and the metrics can be recomputed from that file
with no database at all.

Replaying a frozen snapshot is how a reviewer checks the table. Re-running the
live harness against a fresh database is how we check that the snapshot still
describes the pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

from .judged import JudgedQuery
from .metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k

CONFIGS = ("keyword", "vector", "hybrid_rrf", "hybrid_ranked", "hybrid_explained")


def write_snapshot(
    path: str | Path,
    *,
    corpus: list[dict],
    judged: list[JudgedQuery],
    rankings: dict[str, dict[str, list[str]]],
    note: str = "",
) -> Path:
    payload = {
        "note": note,
        "corpus": corpus,
        "queries": [
            {
                "query_id": item.query_id,
                "query": item.query,
                "judgments": [{"job_id": str(job_id), "grade": grade} for job_id, grade in item.grades.items()],
            }
            for item in judged
        ],
        "rankings": rankings,
    }
    target = Path(path)
    target.write_text(json.dumps(payload, indent=1) + "\n")
    return target


def load_snapshot(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def judged_from_snapshot(snapshot: dict) -> list[JudgedQuery]:
    import uuid

    return [
        JudgedQuery(
            query_id=item["query_id"],
            query=item["query"],
            grades={uuid.UUID(j["job_id"]): int(j["grade"]) for j in item.get("judgments", [])},
        )
        for item in snapshot["queries"]
    ]


def metrics_from_snapshot(snapshot: dict) -> list[dict]:
    judged = judged_from_snapshot(snapshot)
    rows = []
    for config in CONFIGS:
        ranked_by_query = snapshot["rankings"].get(config, {})
        recalls, ndcgs, precisions, reciprocal = [], [], [], []
        for item in judged:
            ranked = ranked_by_query.get(item.query_id, [])
            recalls.append(recall_at_k(ranked, {str(j) for j in item.relevant}, 50))
            ndcgs.append(ndcg_at_k(ranked, {str(j): g for j, g in item.grades.items()}, 10))
            precisions.append(precision_at_k(ranked, {str(j) for j in item.relevant}, 10))
            reciprocal.append(mrr(ranked, {str(j) for j in item.relevant}))
        def average(values):
            return round(sum(values) / len(values), 4) if values else 0.0

        rows.append(
            {
                "config": config,
                "recall_at_50": average(recalls),
                "ndcg_at_10": average(ndcgs),
                "precision_at_10": average(precisions),
                "mrr": average(reciprocal),
            }
        )
    return rows


def intent_breakdown(judged: list[JudgedQuery], scores: dict[str, float]) -> list[dict]:
    """NDCG@10 per query intent, so a weak intent is visible rather than averaged away."""
    buckets: dict[str, list[float]] = {}
    for item in judged:
        if item.query_id in scores:
            buckets.setdefault(item.intent, []).append(scores[item.query_id])
    return [
        {
            "intent": intent,
            "queries": len(values),
            "ndcg_at_10": round(sum(values) / len(values), 4),
        }
        for intent, values in sorted(buckets.items())
    ]


def judged_stats(judged: list[JudgedQuery]) -> dict:
    """How many postings a query had judged relevant: the ceiling P@10 worked against."""
    import statistics

    counts = sorted(len(item.relevant) for item in judged)
    if not counts:
        return {"mean": 0.0, "median": 0.0, "max": 0}
    return {
        "mean": round(sum(counts) / len(counts), 2),
        "median": float(statistics.median(counts)),
        "max": counts[-1],
    }
