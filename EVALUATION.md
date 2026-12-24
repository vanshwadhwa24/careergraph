# Evaluation

Two judged sets, kept apart on purpose.

- **Development set**, `app/eval/judged_live.jsonl`, 30 queries. Every design decision so far was made against it: the dedupe thresholds, whether to fuse, whether the six factors should rank or explain. It is a development set and its numbers are quoted as such.
- **Sealed holdout**, `app/eval/judged_holdout.jsonl`, 25 queries. Written and committed at `e92c3f6` **before any configuration was scored on it**, sha256 `eed34017e58896b8d42cf496c1b51307351344ddead1b55c8bd90d463cff85f4`. It has been measured once. Nothing was tuned afterwards. If a later change is made because of a holdout result, that result is spent and this file has to say so.

Both sets are frozen with their corpus: `app/eval/frozen_snapshot.json` and `app/eval/frozen_holdout.json` carry the corpus rows the judgments reference, the grades, and every configuration's ranked ids. `python -m scripts.eval --frozen <file>` replays a table with no database, so the ground truth cannot die when ingest replaces rows.

## The holdout result

25 queries, 54 postings, candidate limit 50, scored against a sample candidate profile.

| config | Recall@50 | NDCG@10 | P@10 | MRR |
| --- | --- | --- | --- | --- |
| keyword | 0.840 | 0.920 | 0.112 | 0.953 |
| vector | 1.000 | 0.775 | 0.132 | 0.747 |
| hybrid_rrf | 1.000 | 0.943 | 0.136 | 0.947 |
| hybrid_ranked | 1.000 | 0.926 | 0.128 | 0.947 |
| hybrid_explained | 1.000 | 0.943 | 0.136 | 0.947 |

Paired bootstrap against the keyword arm, 1000 resamples over queries:

| config | Δ NDCG@10 | 95% interval |
| --- | --- | --- |
| vector | -0.145 | [-0.282, -0.030] |
| hybrid_rrf | +0.023 | [-0.035, +0.080] |
| hybrid_ranked | +0.006 | [-0.070, +0.069] |
| hybrid_explained | +0.023 | [-0.035, +0.080] |

NDCG@10 by intent (hybrid_explained): entity 0.997 (8 queries), location 1.000 (1), role 0.907 (11), skill 0.923 (5).

### What this says, including what it does not

- **Fusion's advantage over keyword is not established.** +0.023 with an interval of [-0.035, +0.080] crosses zero. The development set said +0.032 with [-0.018, +0.085], also crossing zero. Two sets agreeing on the direction and neither excluding zero is a reason to keep fusing and not a reason to claim a win. The honest sentence is: fusion is the best ordering on both sets and the difference is not significant at 25 to 30 queries.
- **Explainability costs nothing.** `hybrid_explained` scores exactly `hybrid_rrf`, because it is the same ordering with the factor breakdown attached. That is the whole point of the design: the factors were measured as a ranker on the development set (0.810 against 0.878) and kept as the explanation, where they are free.
- **The ranked variant is not significantly worse either.** 0.926 against 0.943, interval [-0.070, +0.069]. On the development set it looked like a clear loss; on the holdout the loss is inside the noise. Both statements are true and the weaker one is the one to publish.
- **Vector search's deficit is the one clear result.** -0.145 with an interval that excludes zero. It finds everything and orders it worst, on both sets.

### Error analysis

Worst holdout queries under `hybrid_explained`:

| query | NDCG@10 | what happened |
| --- | --- | --- |
| `infrastructure security engineer` | 0.280 | Two Baseten security roles are relevant; one ranks far below the other, and unrelated security-adjacent titles (FedRAMP architect, threat intelligence) sit between them. The skill arm matches "security" everywhere and the fused order cannot separate "infrastructure" from "product". |
| `full stack developer java react` | 0.642 | The Java/React posting and a React-only posting both match; the wrong one leads. |
| `enterprise account executive central`, `sales engineer strategic accounts`, `outbound account executive` | 0.900 | Right posting first, a weaker second posting ranked lower than the ideal. |

Three failure buckets worth naming: **generic skill words** ("security", "engineer") match many postings and dilute the fusion; **near-duplicate role families** (two security engineers, two account executives) are ordered arbitrarily because nothing in the features distinguishes them; and **entity queries** (a company name in the query) are nearly free, which is why they score 0.997 and why the mean is flattered.

### What the holdout does not cover

- 25 queries, one judge, no second annotation and no kappa. The blueprint's agreement check is not done.
- 54 postings, so Recall@50 is close to saturated and P@10 is capped by a mean of 2.27 judged-relevant postings per query.
- 8 of 25 queries name a company, which inflates the average; the role and skill intents are where the system actually has to work.
- No salary-band queries, no employment-type queries, no non-English queries, no queries written by anyone but the person who built the system.
- The corpus is two aggregator feeds. A second corpus from an employer's own ATS board is what would test the cross-source path.

## Gates

`.github/workflows/ci.yml` runs the suite against a real Postgres 16 with pgvector and pg_trgm, checks the migration goes up, down and up again, and runs `python -m scripts.eval_gate`. The gate replays the frozen holdout and **fails the build** if `hybrid_explained` drops below NDCG@10 0.90 or Recall@50 0.95, which is a little under today's 0.943 and 1.000 so ordinary noise does not fail a build but a regression does. A test also asserts the checked-in OpenAPI matches the app.

The gate guards the metrics, not the code path: a change that alters retrieval without changing the frozen artefact would not trip it, which is why the test suite runs in the same workflow. A live-corpus gate needs a seeded fixture corpus that is large enough to be interesting, and that is the next thing to build here.
