# API

Generated from `openapi.json` by `python -m scripts.openapi`. Do not edit by hand.

Every endpoint that returns an error answers with `application/problem+json` carrying `code`, `detail` and `request_id`, and every response carries an `x-request-id` header. Requests are rate limited per bearer token.

```bash
TOKEN=$(curl -s -X POST localhost:8000/auth/token -H "content-type: application/json" \
  -d '{"email":"you@example.com","password":"password123"}' | jq -r .access_token)
```

## POST /admin/dedupe

Dedupe

Parameters:

- `x-admin-token` (header, optional)

```bash
curl -s -X POST "localhost:8000/admin/dedupe" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"dry_run":true}'
```

## POST /admin/ingest

Ingest

Parameters:

- `background` (query, optional)
- `x-admin-token` (header, optional)

```bash
curl -s -X POST "localhost:8000/admin/ingest" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"limit":50,"full":false}'
```

## GET /admin/jobs/{job_id}/duplicates

Job Duplicates

Parameters:

- `job_id` (path, required)
- `x-admin-token` (header, optional)

```bash
curl -s -X GET "localhost:8000/admin/jobs/{job_id}/duplicates" \
  -H "authorization: Bearer $TOKEN"
```

## POST /admin/jobs/{job_id}/merge

Merge

Parameters:

- `job_id` (path, required)
- `x-admin-token` (header, optional)

```bash
curl -s -X POST "localhost:8000/admin/jobs/{job_id}/merge" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"into":"<other job id>"}'
```

## POST /admin/jobs/{job_id}/unmerge

Revert Merge

Parameters:

- `job_id` (path, required)
- `x-admin-token` (header, optional)

```bash
curl -s -X POST "localhost:8000/admin/jobs/{job_id}/unmerge" \
  -H "authorization: Bearer $TOKEN"
```

## GET /admin/runs

Runs

Parameters:

- `source` (query, optional)
- `limit` (query, optional)
- `x-admin-token` (header, optional)

```bash
curl -s -X GET "localhost:8000/admin/runs" \
  -H "authorization: Bearer $TOKEN"
```

## GET /auth/me

Me

Parameters:

- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/auth/me" \
  -H "authorization: Bearer $TOKEN"
```

## POST /auth/register

Register

```bash
curl -s -X POST "localhost:8000/auth/register" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"email":"you@example.com","password":"password123"}'
```

## POST /auth/token

Issue Token

```bash
curl -s -X POST "localhost:8000/auth/token" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"email":"you@example.com","password":"password123"}'
```

## GET /conversations

List Conversations

Parameters:

- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/conversations" \
  -H "authorization: Bearer $TOKEN"
```

## POST /conversations

Create

Parameters:

- `authorization` (header, optional)

```bash
curl -s -X POST "localhost:8000/conversations" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"title":"remote python roles"}'
```

## GET /conversations/{conversation_id}

Read Conversation

Parameters:

- `conversation_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/conversations/{conversation_id}" \
  -H "authorization: Bearer $TOKEN"
```

## POST /conversations/{conversation_id}/messages

Post Message

Parameters:

- `conversation_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X POST "localhost:8000/conversations/{conversation_id}/messages" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"message":"remote python backend roles"}'
```

## GET /health

Health

```bash
curl -s -X GET "localhost:8000/health" \
  -H "authorization: Bearer $TOKEN"
```

## GET /jobs/compare

Compare Jobs

Parameters:

- `ids` (query, required)
- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/jobs/compare" \
  -H "authorization: Bearer $TOKEN"
```

## GET /jobs/saved

List Saved

Parameters:

- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/jobs/saved" \
  -H "authorization: Bearer $TOKEN"
```

## GET /jobs/search

Search

Parameters:

- `q` (query, required)
- `remote` (query, optional)
- `min_salary` (query, optional)
- `location` (query, optional)
- `employment_type` (query, optional)
- `posted_within_days` (query, optional)
- `limit` (query, optional)
- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/jobs/search" \
  -H "authorization: Bearer $TOKEN"
```

## GET /jobs/{job_id}

Read Job

Parameters:

- `job_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/jobs/{job_id}" \
  -H "authorization: Bearer $TOKEN"
```

## POST /jobs/{job_id}/dismiss

Dismiss Job

Parameters:

- `job_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X POST "localhost:8000/jobs/{job_id}/dismiss" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"reason":"not remote"}'
```

## POST /jobs/{job_id}/events

Record Event

Parameters:

- `job_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X POST "localhost:8000/jobs/{job_id}/events" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"kind":"click","idempotency_key":"click-1"}'
```

## DELETE /jobs/{job_id}/save

Unsave Job

Parameters:

- `job_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X DELETE "localhost:8000/jobs/{job_id}/save" \
  -H "authorization: Bearer $TOKEN"
```

## POST /jobs/{job_id}/save

Save Job

Parameters:

- `job_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X POST "localhost:8000/jobs/{job_id}/save" \
  -H "authorization: Bearer $TOKEN" \
  -H "content-type: application/json" \
  -d '{"note":"worth a look"}'
```

## GET /memory

List Memory

Parameters:

- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/memory" \
  -H "authorization: Bearer $TOKEN"
```

## GET /memory/history

Memory History

Parameters:

- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/memory/history" \
  -H "authorization: Bearer $TOKEN"
```

## DELETE /memory/{preference_id}

Delete Memory

Parameters:

- `preference_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X DELETE "localhost:8000/memory/{preference_id}" \
  -H "authorization: Bearer $TOKEN"
```

## POST /memory/{preference_id}/confirm

Confirm Memory

Parameters:

- `preference_id` (path, required)
- `authorization` (header, optional)

```bash
curl -s -X POST "localhost:8000/memory/{preference_id}/confirm" \
  -H "authorization: Bearer $TOKEN"
```

## GET /metrics

Metrics

```bash
curl -s -X GET "localhost:8000/metrics" \
  -H "authorization: Bearer $TOKEN"
```

## GET /profile

Read Profile

Parameters:

- `authorization` (header, optional)

```bash
curl -s -X GET "localhost:8000/profile" \
  -H "authorization: Bearer $TOKEN"
```

## PUT /profile

Update Profile

Parameters:

- `authorization` (header, optional)

```bash
curl -s -X PUT "localhost:8000/profile" \
  -H "authorization: Bearer $TOKEN"
```
