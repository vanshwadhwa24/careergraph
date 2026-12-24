"""Compare retrieval configurations on the judged set.

    python -m scripts.eval --judged app/eval/judged_live.jsonl
    python -m scripts.eval --template queries.txt > app/eval/judged_live.jsonl

The template mode writes a blank judging sheet from the live corpus: one line
per query with the corpus listed, ready for hand judgments. Nothing is scored
until the judgments are in the file.
"""

from __future__ import annotations

import argparse

from app.db import session_scope
from app.eval.frozen import (
    intent_breakdown,
    judged_stats,
    load_snapshot,
    metrics_from_snapshot,
    write_snapshot,
)
from app.eval.harness import arm_overlap, compare, compare_with_intervals, live_corpus, rankings_for
from app.eval.judged import load_judged, template
from app.observability import configure_logging
from app.services.embeddings import get_embedder


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval configurations.")
    parser.add_argument("--judged", help="Judged queries, one JSON object per line.")
    parser.add_argument("--template", help="File of queries, one per line, to turn into a judging sheet.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--overlap-k", type=int, default=20)
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Score against a sample candidate profile, so hybrid_ranked differs from RRF.",
    )
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--freeze", help="Write a frozen snapshot (corpus, judgments, rankings) to this path.")
    parser.add_argument("--frozen", help="Replay a frozen snapshot and print its table, with no database.")
    parser.add_argument("--intents", action="store_true", help="Break NDCG@10 down by query intent.")
    args = parser.parse_args()

    configure_logging()

    if args.frozen:
        snapshot = load_snapshot(args.frozen)
        print(f"frozen snapshot: {snapshot.get('note', '')}")
        print(f"{'config':16} {'Recall@50':>10} {'NDCG@10':>9} {'P@10':>7} {'MRR':>7}")
        for row in metrics_from_snapshot(snapshot):
            print(
                f"{row['config']:16} {row['recall_at_50']:10.3f} {row['ndcg_at_10']:9.3f} "
                f"{row['precision_at_10']:7.3f} {row['mrr']:7.3f}"
            )
        return

    with session_scope() as session:
        if args.template:
            queries = [
                line.strip()
                for line in open(args.template, encoding="utf-8").read().splitlines()
                if line.strip()
            ]
            print(template(queries, live_corpus(session)), end="")
            return

        if not args.judged:
            parser.error("pass --judged or --template")

        profile = None
        if args.profile:
            from app.models import Profile

            profile = Profile(
                headline="Backend engineer, Python and Postgres",
                target_roles=["backend engineer", "software engineer"],
                skills=["python", "fastapi", "postgresql", "sql", "react"],
                locations=["India"],
                seniority="mid",
                min_salary=30000,
            )

        judged = load_judged(args.judged)
        stats = judged_stats(judged)
        print(
            f"{len(judged)} judged queries, candidate limit {args.limit}, "
            f"judged relevant per query: mean {stats['mean']}, median {stats['median']}, max {stats['max']}"
        )
        print(f"{'config':16} {'Recall@50':>10} {'NDCG@10':>9} {'P@10':>7} {'MRR':>7}")
        for result in compare(session, get_embedder(), judged, limit=args.limit, profile=profile):
            print(
                f"{result.config:16} {result.recall_at_50:10.3f} {result.ndcg_at_10:9.3f} "
                f"{result.precision_at_10:7.3f} {result.mrr:7.3f}"
            )
        print(f"keyword/vector top-{args.overlap_k} overlap: {arm_overlap(session, get_embedder(), judged, k=args.overlap_k)}")
        print()
        print(f"{'config':16} {'NDCG@10':>8} {'vs keyword':>11} {'95% interval':>18}")
        for row in compare_with_intervals(
            session, get_embedder(), judged, limit=args.limit, profile=profile, iterations=args.iterations
        ):
            interval = f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]" if row["config"] != "keyword" else ""
            print(
                f"{row['config']:16} {row['ndcg_at_10']:8.3f} {row['delta']:+11.3f} {interval:>18}"
            )
        print("A wide interval is the honest result at this size.")

        if args.intents:
            from app.eval.harness import per_query_ndcg

            scores = dict(
                zip(
                    [item.query_id for item in judged],
                    per_query_ndcg(
                        session, get_embedder(), judged, config="hybrid_explained", limit=args.limit, profile=profile
                    ),
                )
            )
            print()
            print("NDCG@10 by intent (hybrid_explained):")
            for row in intent_breakdown(judged, scores):
                print(f"  {row['intent']:12} {row['queries']:3} queries  {row['ndcg_at_10']:.3f}")

        if args.freeze:
            path = write_snapshot(
                args.freeze,
                corpus=live_corpus(session),
                judged=judged,
                rankings=rankings_for(session, get_embedder(), judged, limit=args.limit, profile=profile),
                note=f"{len(judged)} queries, candidate limit {args.limit}, profile={'yes' if args.profile else 'no'}",
            )
            print(f"frozen snapshot written to {path}")


if __name__ == "__main__":
    main()
