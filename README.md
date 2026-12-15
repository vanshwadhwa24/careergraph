# CareerGraph

Job discovery and recommendation for people who would rather describe what they want than fill in another filter form: plain-language search over a job database, hybrid retrieval, a ranking that explains itself, and an agent that can search, shortlist and remember preferences.

**Status: in progress.** This is an MVP slice, built and run end to end on Postgres 16 with pgvector 0.6.2. What is verified and what is not is listed under [Status](#status) below.

## What it does

- Stores job postings in Postgres with both a full-text index and a vector index.
- Ingests postings from Remotive's public JSON API, idempotently.
- Answers `GET /jobs/search?q=...` with ranked results, and every result carries the factors that produced its score plus the gaps it found (missing skills, salary below your floor, role more senior than your target, location).
- Saves, unsaves and dismisses jobs per user. Dismissed jobs drop out of later searches.
- Runs a conversational agent that calls tools (`search_jobs`, `get_job`, `save_job`, `dismiss_job`, `get_profile`), explains matches in a sentence, and extracts durable preferences into rows so they persist across conversations.
- Signs users in with bearer tokens, scopes every write to the caller, logs one JSON line per request and exposes Prometheus-style counters at `/metrics`.

## Status

Verified in the environment it was built in:

- `alembic upgrade head` against PostgreSQL 16.2 with pgvector 0.6.2, creating 9 tables, a stored `tsvector` column, a GIN index on it and an HNSW index on the 384-dimension embedding column.
- `python -m scripts.ingest --limit 150` against the live Remotive API: 12 postings fetched, 12 inserted, 12 embedded.
- The API served under `uvicorn`: register, token, profile, search, save, shortlist, conversation and admin ingest endpoints all returned 2xx on real ingested data.
- `pytest`: 35 tests pass against a real Postgres (schema, retrieval, ranking, agent loop, ingestion, API).

Not verified, and not claimed:

- The Dockerfile and `docker-compose.yml` were written but never built here: the build environment had no Docker daemon.
- The OpenAI provider (`EMBEDDING_PROVIDER=openai`, `LLM_PROVIDER=openai`) is implemented but was never called against the live API, because there was no API key. The agent loop itself is covered by tests that drive it with a scripted LLM.
- Only one job source is wired up (Remotive). Nothing else has been tested against real postings.
- No rate limiting, no refresh tokens, no account recovery, no admin UI.

## Architecture

A modular monolith: one FastAPI process, one Postgres, no queue and no Redis yet.

```
app/
  main.py            app factory, /health, /metrics
  api/               auth, profile, jobs, conversations, admin (ingest)
  models.py          SQLAlchemy schema
  services/
    ingest.py        Remotive fetch, normalise, upsert
    embeddings.py    local bge-small (default), hashing, OpenAI
    retrieval.py     keyword + vector candidates, RRF fusion
    ranking.py       weighted, explainable scoring
    search.py        the pipeline the API and the agent share
    agent.py         tool-calling loop
    llm.py           provider interface: OpenAI, scripted stub
    memory.py        preference extraction and storage
  observability.py   JSON request logs, counters
migrations/          Alembic, one initial revision
scripts/             ingest and re-embed CLIs
tests/               pytest, against a real Postgres
```

Why this shape:

- **FastAPI** for typed request/response models and the OpenAPI schema, which makes the API testable with `TestClient` and nothing else.
- **Postgres for everything** (relational data, full-text, vectors) because one store keeps the schema, the joins and the ranking in one place. Splitting a vector store out is a scaling decision that this MVP has no evidence for.
- **No Redis** yet: there is no cache to warm, no session state to share and no rate limit to enforce. Ingestion runs as a CLI or a background task. Redis becomes worth it when ingestion needs a queue with retries, and that is a change with a reason attached.
- **No microservices**: the whole system is a few thousand lines and one deployable. Splitting it would add network hops and failure modes without removing work.

## Data model

| Table | Responsibility |
| --- | --- |
| `users` | email, PBKDF2 password hash |
| `profiles` | one per user: headline, target roles, skills, locations, seniority, salary floor |
| `jobs` | postings, unique on `(source, external_id)`, plus `content_hash` |
| `conversations`, `messages` | chat transcript, including tool calls and their results |
| `preferences` | durable facts learned from conversations, unique on `(user_id, kind, key)` |
| `saved_jobs`, `dismissed_jobs` | per-user shortlist and rejections, unique on `(user_id, job_id)` |

Decisions worth naming:

- **`search_tsv` is a stored generated column**, so the index can never drift from the row. It is built from title, company, description and a denormalised `tags_text`, because a `jsonb` array does not go into `to_tsvector` directly.
- **`embedding` is `vector(384)` with an HNSW index** using `vector_cosine_ops`. 384 is bge-small's dimension; changing the model's dimension is a migration, not a config change.
- **`unique(source, external_id)` plus `content_hash`** makes ingestion safe to re-run: unchanged rows are skipped, changed rows are updated in place.
- **Preferences are rows, not chat history.** A preference outlives the conversation that produced it, and the user can be shown exactly what the system thinks it knows.

Bottlenecks to expect as data grows: the HNSW index needs `maintenance_work_mem` and takes time to build on bulk loads; `ts_rank_cd` over a large table wants the GIN index and a candidate limit, which is why retrieval caps both candidate lists; `profiles.skills` as `jsonb` is fine for scoring in Python but would need a real join table if skill matching ever moves into SQL.

## Retrieval and ranking

1. **Keyword candidates**: `websearch_to_tsquery` against `search_tsv`, ranked by `ts_rank_cd`. If the AND-ed query finds nothing, the same terms are retried with OR semantics.
2. **Vector candidates**: cosine distance against the query embedding, ordered by the HNSW index.
3. **Fusion**: reciprocal rank fusion (`score = Σ 1/(k + rank)`, k=60). RRF is used because `ts_rank_cd` and cosine distance live on different scales and fusing ranks needs no per-query tuning.
4. **Scoring**: a weighted sum of semantic similarity, keyword match, skill overlap, location fit, recency and salary, with every factor keeping the sentence that explains it:

```
- 0.621 | Full-Stack Developer @ Fluence International, Inc. | Worldwide
    why: semantic similarity 0.62; keyword match 1.00; 2/6 of your skills named in the posting;
         remote, which matches what you asked for; posted 15 day(s) ago; salary not published
    gaps: ['does not mention python, fastapi, sql, postgresql']
```

## The agent

`JobAgent` sends the conversation plus five tool schemas to the model, executes whatever tool calls come back, appends the results as tool messages, and stops when the model answers without a tool call (capped at 6 steps). Every step is persisted, so a conversation can be replayed.

Preference extraction is a separate structured-output call with a JSON schema, and the result is upserted into `preferences`. The system prompt carries the profile and the stored preferences, which is what makes a later conversation remember that you only want remote roles.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/auth/register`, `/auth/token` | create an account, get a bearer token |
| GET | `/auth/me` | who the token belongs to |
| GET, PUT | `/profile` | read or replace the candidate profile |
| GET | `/jobs/search?q=&remote=&min_salary=&location=&limit=` | ranked, explained search |
| GET | `/jobs/{id}` | one job with its scoring factors |
| POST, DELETE | `/jobs/{id}/save` | shortlist a job |
| POST | `/jobs/{id}/dismiss` | reject a job; it leaves later searches |
| GET | `/jobs/saved` | the shortlist |
| POST | `/conversations`, `/conversations/{id}/messages` | start a chat, send a message |
| GET | `/conversations/{id}` | transcript with tool calls |
| POST | `/admin/ingest` | run ingestion (needs `X-Admin-Token`) |
| GET | `/health`, `/metrics` | liveness with a database check, counters |

```bash
TOKEN=$(curl -s -X POST localhost:8000/auth/token -H 'content-type: application/json' \
  -d '{"email":"you@example.com","password":"password123"}' | jq -r .access_token)

curl -s "localhost:8000/jobs/search?q=python%20backend%20sql&limit=3" \
  -H "authorization: Bearer $TOKEN" | jq '.results[0] | {score, factors, gaps}'
```

## Running it

```bash
cp .env.example .env          # then set TOKEN_SECRET
docker compose up -d db       # Postgres 16 with pgvector
pip install -r requirements-dev.txt
alembic upgrade head
python -m scripts.ingest --limit 200
uvicorn app.main:app --reload
```

Without Docker, point `DATABASE_URL` at any Postgres 14+ with the `vector` extension available; the migration creates the extension itself.

## Configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `DATABASE_URL` | local Postgres | must have pgvector |
| `TOKEN_SECRET` | `dev-secret-change-me` | signs bearer tokens |
| `EMBEDDING_PROVIDER` | `local` | `local`, `hash` or `openai` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | downloaded on first use, about 90 MB |
| `LLM_PROVIDER` | `stub` | `stub` or `openai` |
| `OPENAI_API_KEY` | empty | needed for the `openai` providers |
| `ADMIN_TOKEN` | empty | enables `POST /admin/ingest` when set |

`EMBEDDING_PROVIDER=hash` is a dependency-free token-hashing embedder: deterministic and offline, good enough for tests, and it captures lexical overlap rather than meaning. `local` is the default because real sentence embeddings are what make semantic search work.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                        # starts a temporary Postgres via pgserver if TEST_DATABASE_URL is unset
TEST_DATABASE_URL=postgresql+psycopg://user@host/careergraph_test pytest
pytest -m network             # the live Remotive call
```

The suite runs against a real Postgres, because the interesting parts are the generated `tsvector` column, the HNSW index and the hybrid SQL. Tests cover schema and migrations, salary parsing, ingestion idempotency, retrieval and filters, ranking factors and gaps, the agent loop with a scripted LLM, preference storage, auth, and the API endpoints. The local embedding model has its own test, skipped when `fastembed` is absent.

## Known limits and next steps

- One source. A second feed (an ATS API, a Greenhouse board) is the next ingestion job, and the normaliser is already separated from the fetch.
- Ranking weights are hand-set. The next honest step is a small labelled set of saved and dismissed jobs and a learned re-ranker, not more weights.
- No evaluation harness for the agent yet. `tests/` covers behaviour, not answer quality.
- No pagination, no saved-search alerts, no notifications.
