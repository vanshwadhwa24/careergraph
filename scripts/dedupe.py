"""Report or apply cross-source duplicates.

    python -m scripts.dedupe --report          # what would merge, and why
    python -m scripts.dedupe --apply           # merge the confident ones
    python -m scripts.dedupe --calibrate       # precision and recall on the labelled sample
    python -m scripts.dedupe --stats           # how much of the corpus is a merge
"""

from __future__ import annotations

import argparse
import json
import logging
import pathlib

from app.db import session_scope
from app.observability import configure_logging
from app.services.dedupe import (
    DEFAULT_APPLY_THRESHOLD,
    DuplicateError,
    DEFAULT_TITLE_THRESHOLD,
    calibration_report,
    duplicate_rate,
    find_candidates,
    merge_jobs,
)

logger = logging.getLogger("careergraph.dedupe")
SAMPLE = pathlib.Path(__file__).parent.parent / "tests" / "fixtures" / "dedupe_pairs.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-source duplicate report.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--report", action="store_true", help="List candidate pairs, merge nothing.")
    group.add_argument("--apply", action="store_true", help="Merge pairs over the apply threshold.")
    group.add_argument("--calibrate", action="store_true", help="Score the labelled sample.")
    group.add_argument("--stats", action="store_true", help="Duplicate rate of the live corpus.")
    parser.add_argument("--title-threshold", type=float, default=DEFAULT_TITLE_THRESHOLD)
    parser.add_argument("--apply-threshold", type=float, default=DEFAULT_APPLY_THRESHOLD)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    configure_logging()

    if args.calibrate:
        pairs = json.loads(SAMPLE.read_text())
        print(f"labelled sample: {len(pairs)} pairs, title gate {args.title_threshold:.2f}")
        for row in calibration_report(pairs, title_threshold=args.title_threshold):
            print(
                f"  threshold {row['threshold']:.2f}  precision {row['precision']:.3f}  "
                f"recall {row['recall']:.3f}  ({row['true_positives']} TP, {row['false_positives']} FP "
                f"of {row['positives']} duplicates)"
            )
        return

    with session_scope() as session:
        if args.stats:
            print(json.dumps(duplicate_rate(session), indent=2))
            return

        candidates = find_candidates(
            session, title_threshold=args.title_threshold, limit=args.limit
        )
        print(f"{len(candidates)} candidate pairs")

        for candidate in candidates:
            verdict = "merge" if (
                not candidate.seniority_mismatch and candidate.score >= args.apply_threshold
            ) else "review"
            print(
                f"  {candidate.score:.3f} {verdict:6} {candidate.method:13} "
                f"{candidate.loser.title!r} [{candidate.loser.source}] -> "
                f"{candidate.winner.title!r} [{candidate.winner.source}]  {candidate.reason}"
            )

        applied = 0
        if args.apply:
            # A group of variants ("the same role, one row per state") has a
            # pair for every combination, and a pair is only mergeable while
            # both rows are unmerged. One pass leaves a chain; repeat until the
            # group has collapsed onto its richest row.
            for _ in range(5):
                pass_merges = 0
                for candidate in find_candidates(
                    session, title_threshold=args.title_threshold, limit=args.limit
                ):
                    if candidate.seniority_mismatch or candidate.score < args.apply_threshold:
                        continue
                    try:
                        merge_jobs(
                            session,
                            loser=candidate.loser,
                            winner=candidate.winner,
                            method=candidate.method,
                            score=candidate.score,
                            actor="scripts.dedupe",
                            reason=candidate.reason,
                        )
                    except DuplicateError:
                        continue
                    pass_merges += 1
                applied += pass_merges
                if pass_merges == 0:
                    break

        print(f"applied {applied} merges" if args.apply else "dry run: nothing merged")


if __name__ == "__main__":
    main()
