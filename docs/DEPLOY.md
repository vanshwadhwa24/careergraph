# Deploying

One Docker image, one managed Postgres with `pgvector`, migrations on start.

## Render (free, no card)

1. `render.yaml` at the repository root is a blueprint: a free web service on the `Dockerfile` and a free Postgres 16. Apply it from the Render dashboard ("New → Blueprint") against this repository, or create the two resources by hand with the same environment variables.
2. Set `DATABASE_URL` from the managed database, let Render generate `TOKEN_SECRET`, and keep `EMBEDDING_PROVIDER=hash` and `LLM_PROVIDER=stub` so the deploy needs no third-party key. `local` embeddings download a 90 MB model on first use, which a free instance will not thank you for.
3. The container runs `alembic upgrade head` before starting uvicorn, so a deploy is the release step. A failed migration stops the container rather than serving a half-migrated schema.
4. Seed the corpus: `curl -X POST $URL/admin/ingest -H "X-Admin-Token: $ADMIN_TOKEN" -H 'content-type: application/json' -d '{"limit":50,"source":"jobicy"}'`, once per source. `POST /admin/dedupe` with `{"dry_run": false}` then merges what it finds.
5. Smoke it: `python -m scripts.smoke https://your-service.onrender.com`. It registers a throwaway account, searches, saves, records an event, compares two results and checks a problem+json 404.

## What the free tier does not give you

- The instance sleeps when idle, so the first request after a quiet spell takes a few seconds. That is the free tier, not a bug, and the README says so rather than quoting a cold-start latency as a warm one.
- The free Postgres has a storage and connection cap. Fine for a 60-posting demo, not for a crawl.
- No dashboard and no alerts. `GET /metrics` exposes Prometheus counters and `GET /health` does a database check, which is what an uptime pinger and a hosted dashboard would read from.

## Anywhere else

`Dockerfile` is a two-stage build running as a non-root user and needs only `DATABASE_URL`, `TOKEN_SECRET` and the `vector` and `pg_trgm` extensions on the database. Fly.io, Railway and a plain VM all work the same way; the only hard requirement is a Postgres that can `CREATE EXTENSION vector` and `CREATE EXTENSION pg_trgm`.
