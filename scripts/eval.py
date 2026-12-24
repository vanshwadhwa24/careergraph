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
from app.eval.harness import arm_overlap, compare, live_corpus
from app.eval.judged import load_judged, template
from app.observability import configure_logging
from app.services.embeddings import get_embedder


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval configurations.")
    parser.add_argument("--judged", help="Judged queries, one JSON object per line.")
    parser.add_argument("--template", help="File of queries, one per line, to turn into a judging sheet.")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--overlap-k", type=int, default=20)
    args = parser.parse_args()

    configure_logging()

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

        judged = load_judged(args.judged)
        print(f"{len(judged)} judged queries, candidate limit {args.limit}")
        print(f"{'config':16} {'Recall@50':>10} {'NDCG@10':>9} {'P@10':>7} {'MRR':>7}")
        for result in compare(session, get_embedder(), judged, limit=args.limit):
            print(
                f"{result.config:16} {result.recall_at_50:10.3f} {result.ndcg_at_10:9.3f} "
                f"{result.precision_at_10:7.3f} {result.mrr:7.3f}"
            )
        print(f"keyword/vector top-{args.overlap_k} overlap: {arm_overlap(session, get_embedder(), judged, k=args.overlap_k)}")


if __name__ == "__main__":
    main()
