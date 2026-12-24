from __future__ import annotations

import pytest

from app.eval.judged import JudgedQuery, load_judged
from app.eval.metrics import mrr, ndcg_at_k, overlap_at_k, precision_at_k, recall_at_k
from app.eval.harness import compare


def test_recall_and_precision_are_hand_checkable():
    ranked = ["a", "b", "c", "d"]
    relevant = {"a", "c", "z"}
    assert recall_at_k(ranked, relevant, 2) == 0.3333 or recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert precision_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 50) == pytest.approx(2 / 3)
    assert recall_at_k(ranked, set(), 10) == 0.0


def test_ndcg_matches_a_hand_computed_example():
    # gains: a=2^3-1=7 at rank 1, b=0, c=2^1-1=1 at rank 3
    # dcg  = 7/log2(2) + 0 + 1/log2(4) = 7 + 0.5 = 7.5
    # ideal= [7, 1] -> 7 + 1/log2(3) = 7.63093
    ranked = ["a", "b", "c"]
    grades = {"a": 3, "c": 1}
    assert ndcg_at_k(ranked, grades, 10) == pytest.approx(7.5 / (7 + 1 / 1.5849625007211563), rel=1e-9)
    # Order matters: the marginal result first scores lower.
    assert ndcg_at_k(["c", "b", "a"], grades, 10) < ndcg_at_k(ranked, grades, 10)


def test_mrr_and_overlap():
    assert mrr(["x", "a", "b"], {"a"}) == 0.5
    assert mrr(["x", "y"], {"a"}) == 0.0
    assert overlap_at_k(["a", "b"], ["a", "b"], 10) == 1.0
    assert overlap_at_k(["a", "b"], ["c", "d"], 10) == 0.0
    assert overlap_at_k(["a", "b", "c"], ["a", "b", "z"], 3) == 0.5


def test_judged_loader_reads_jsonl(tmp_path):
    path = tmp_path / "judged.jsonl"
    path.write_text(
        '{"query_id": "q01", "query": "python backend", "judgments": '
        '[{"job_id": "00000000-0000-0000-0000-000000000001", "grade": 2}]}\n'
    )
    judged = load_judged(path)
    assert len(judged) == 1
    assert judged[0].query == "python backend"
    assert len(judged[0].relevant) == 1


def test_the_harness_runs_every_config_on_the_seeded_corpus(session, seeded_jobs, embedder, user):
    judged = [
        JudgedQuery(
            query_id="q01",
            query="python backend fastapi postgres",
            grades={seeded_jobs[0].id: 3},
        )
    ]
    results = compare(session, embedder, judged, limit=10, user=user)
    assert [result.config for result in results] == [
        "keyword",
        "vector",
        "hybrid_rrf",
        "hybrid_ranked",
        "hybrid_explained",
    ]
    for result in results:
        assert result.queries == 1
        assert 0.0 <= result.ndcg_at_10 <= 1.0
    # The posting the query was written for is found by every configuration.
    assert all(result.recall_at_50 == 1.0 for result in results)


def test_the_frozen_snapshot_replays_without_a_database():
    """The ground truth survives ingest: the committed snapshot replays its table."""
    import pathlib

    from app.eval.frozen import judged_stats, judged_from_snapshot, load_snapshot, metrics_from_snapshot

    snapshot = load_snapshot(pathlib.Path(__file__).parent.parent / "app/eval/frozen_snapshot.json")
    rows = {row["config"]: row for row in metrics_from_snapshot(snapshot)}

    assert len(snapshot["corpus"]) >= 50
    assert len(snapshot["queries"]) == 30
    assert rows["keyword"]["recall_at_50"] == pytest.approx(0.672, abs=0.001)
    assert rows["hybrid_rrf"]["ndcg_at_10"] == pytest.approx(0.878, abs=0.001)
    # Every judged job id resolves to a corpus row in the same file.
    corpus_ids = {row["id"] for row in snapshot["corpus"]}
    for item in judged_from_snapshot(snapshot):
        assert {str(job_id) for job_id in item.relevant} <= corpus_ids
    stats = judged_stats(judged_from_snapshot(snapshot))
    assert stats["mean"] > 1.0 and stats["max"] >= 3


def test_judged_stats_reports_the_ceiling_precision_worked_against():
    from app.eval.frozen import judged_stats

    judged = [
        JudgedQuery(query_id="a", query="x", grades={"1": 2, "2": 1}),
        JudgedQuery(query_id="b", query="y", grades={"3": 3}),
    ]
    stats = judged_stats(judged)
    assert stats["mean"] == 1.5
    assert stats["median"] == 1.5
    assert stats["max"] == 2


def test_the_explained_config_keeps_rrf_order_and_attaches_the_reason(session, seeded_jobs, embedder):
    """The factors explain the result; they do not move it."""
    from app.eval.harness import ranked_ids
    from app.services.ranking import score_job
    from app.services.retrieval import HybridRetriever, SearchFilters

    query = "python backend fastapi postgres"
    rrf = ranked_ids(session, embedder, query, "hybrid_rrf", limit=10)
    explained = ranked_ids(session, embedder, query, "hybrid_explained", limit=10)
    assert explained == rrf

    retriever = HybridRetriever(session, embedder)
    retrieved = retriever.search(query, filters=SearchFilters(), limit=10)
    from app.models import Profile

    profile = Profile(skills=["python"], target_roles=["backend engineer"], locations=[], seniority="mid")
    for item in retrieved:
        scored = score_job(profile, item)
        assert scored.factors, "every result carries its reasons"
        assert scored.factors[0].detail
