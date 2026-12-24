"""Test fixtures.

The suite runs against a real PostgreSQL with pgvector: the schema, the
generated tsvector column, the HNSW index and the hybrid queries are the same
ones production uses. Point TEST_DATABASE_URL at a disposable database, or let
the fixture start a temporary Postgres from the `pgserver` package.
"""

from __future__ import annotations

import os
import pathlib
import tempfile
from datetime import datetime, timedelta, timezone

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app import db as db_module
from app.config import get_settings
from app.models import Job, User
from app.security import hash_password
from app.services.embeddings import HashingEmbedder

TRUNCATE = (
    "TRUNCATE users, profiles, jobs, job_duplicates, ingestion_runs, conversations, messages, "
    "preferences, saved_jobs, dismissed_jobs CASCADE"
)


def _test_database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL")
    if url:
        return url
    pgserver = pytest.importorskip("pgserver", reason="Set TEST_DATABASE_URL or pip install pgserver")
    pgdata = pathlib.Path(tempfile.mkdtemp(prefix="careergraph-pg-"))
    server = pgserver.get_server(pgdata)
    return server.get_uri().replace("postgresql://", "postgresql+psycopg://", 1)


@pytest.fixture(scope="session")
def database_url() -> str:
    url = _test_database_url()
    os.environ["DATABASE_URL"] = url
    # Deterministic, offline embeddings for the suite; the local model has its
    # own test below.
    os.environ["EMBEDDING_PROVIDER"] = "hash"
    get_settings.cache_clear()

    engine = create_engine(url, future=True)
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
    engine.dispose()

    command.upgrade(Config("alembic.ini"), "head")
    db_module.configure(url)
    yield url


@pytest.fixture()
def engine(database_url):
    return db_module.get_engine()


@pytest.fixture()
def session(engine):
    factory = db_module.get_session_factory()
    session = factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()
        with engine.begin() as connection:
            connection.execute(text(TRUNCATE))


@pytest.fixture()
def client(database_url):
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def embedder() -> HashingEmbedder:
    return HashingEmbedder(get_settings().embedding_dim)


@pytest.fixture()
def user(session) -> User:
    user = User(email="vansh@example.com", password_hash=hash_password("password123"))
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@pytest.fixture()
def auth_headers(client, user) -> dict[str, str]:
    response = client.post("/auth/token", json={"email": user.email, "password": "password123"})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _make_job(embedder, **overrides) -> Job:
    defaults = dict(
        source=overrides.get("source", "test"),
        external_id=overrides["external_id"],
        title=overrides["title"],
        company=overrides["company"],
        location=overrides.get("location", "Worldwide"),
        locations=overrides.get("locations", [overrides.get("location", "Worldwide")]),
        remote=overrides.get("remote", True),
        employment_type=overrides.get("employment_type", "full_time"),
        category=overrides.get("category", "Software Development"),
        salary_min=overrides.get("salary_min"),
        salary_max=overrides.get("salary_max"),
        salary_currency=overrides.get("salary_currency", "USD"),
        description=overrides.get("description", ""),
        tags=overrides.get("tags", []),
        tags_text=" ".join(overrides.get("tags", [])),
        url=overrides.get("url", f"https://example.com/{overrides['external_id']}"),
        posted_at=overrides.get("posted_at", datetime.now(timezone.utc) - timedelta(days=2)),
        content_hash=overrides.get("content_hash", overrides["external_id"]),
    )
    text_for_embedding = " ".join(
        [defaults["title"], defaults["company"], defaults["category"], " ".join(defaults["tags"]), defaults["description"]]
    )
    job = Job(**defaults)
    job.embedding = embedder.embed([text_for_embedding])[0]
    return job


@pytest.fixture()
def make_job(session, embedder):
    """Create one job and return it, with overrides for the fields a test cares about."""

    def factory(**overrides):
        job = _make_job(embedder, **overrides)
        session.add(job)
        session.commit()
        session.refresh(job)
        return job

    return factory


@pytest.fixture()
def seeded_jobs(session, embedder) -> list[Job]:
    jobs = [
        _make_job(
            embedder,
            external_id="job-1",
            title="Senior Python Backend Engineer",
            company="Acme",
            tags=["python", "fastapi", "postgresql", "sql"],
            description="Build APIs with FastAPI and Postgres. Design SQL schemas and tune queries.",
            salary_min=40000,
            salary_max=60000,
        ),
        _make_job(
            embedder,
            external_id="job-2",
            title="Data Analyst",
            company="Beta",
            tags=["sql", "excel", "tableau"],
            description="Build reporting dashboards and weekly numbers for the ops team.",
            location="India",
            remote=False,
            salary_min=12000,
            salary_max=18000,
            posted_at=datetime.now(timezone.utc) - timedelta(days=30),
        ),
        _make_job(
            embedder,
            external_id="job-3",
            title="Machine Learning Intern",
            company="Gamma",
            tags=["python", "pytorch", "llm"],
            description="Train models in python, evaluate them, write it up.",
            salary_min=15000,
            salary_max=20000,
            posted_at=datetime.now(timezone.utc) - timedelta(days=90),
        ),
    ]
    session.add_all(jobs)
    session.commit()
    for job in jobs:
        session.refresh(job)
    return jobs
