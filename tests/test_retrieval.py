from __future__ import annotations

from app.services.retrieval import HybridRetriever, SearchFilters


def test_hybrid_search_returns_relevant_job_first(session, embedder, seeded_jobs):
    retriever = HybridRetriever(session, embedder)
    results = retriever.search("python backend engineer with sql and postgres", limit=5)

    assert results
    titles = [item.job.title for item in results]
    assert titles[0] == "Senior Python Backend Engineer"
    assert all(item.fused_score > 0 for item in results)


def test_keyword_only_match_is_found(session, embedder, seeded_jobs):
    retriever = HybridRetriever(session, embedder)
    results = retriever.search("tableau dashboards", limit=5)
    assert any(item.job.title == "Data Analyst" for item in results)


def test_filters_are_applied(session, embedder, seeded_jobs):
    retriever = HybridRetriever(session, embedder)

    on_site = retriever.search("sql", filters=SearchFilters(remote=False), limit=5)
    assert {item.job.title for item in on_site} == {"Data Analyst"}

    well_paid = retriever.search("engineer", filters=SearchFilters(min_salary=50000), limit=5)
    assert all((item.job.salary_max or 0) >= 50000 for item in well_paid)

    in_india = retriever.search("analyst", filters=SearchFilters(location="india"), limit=5)
    assert {item.job.title for item in in_india} == {"Data Analyst"}


def test_dismissed_jobs_can_be_excluded(session, embedder, seeded_jobs):
    retriever = HybridRetriever(session, embedder)
    excluded = frozenset({seeded_jobs[0].id})
    results = retriever.search("python backend", filters=SearchFilters(exclude_ids=excluded), limit=5)
    assert all(item.job.id != seeded_jobs[0].id for item in results)


def test_empty_query_returns_nothing(session, embedder, seeded_jobs):
    retriever = HybridRetriever(session, embedder)
    assert retriever.search("   ", limit=5) == []
