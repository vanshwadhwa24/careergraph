"""Fail the build when the measured ranking regresses.

Two gates, because they catch different failures:

- the frozen holdout snapshot must still reproduce its table and clear a floor,
  which catches a change that silently alters metrics;
- the test suite catches a change that breaks behaviour.

The floor is deliberately a little below today's number rather than equal to
it, so ordinary noise does not fail a build but a real regression does.
"""

from __future__ import annotations

import pathlib
import sys

from app.eval.frozen import load_snapshot, metrics_from_snapshot

ROOT = pathlib.Path(__file__).parent.parent
HOLDOUT = ROOT / "app" / "eval" / "frozen_holdout.json"

NDCG_FLOOR = 0.90
RECALL_FLOOR = 0.95


def main() -> int:
    snapshot = load_snapshot(HOLDOUT)
    rows = {row["config"]: row for row in metrics_from_snapshot(snapshot)}
    explained = rows.get("hybrid_explained")
    if explained is None:
        print("gate: hybrid_explained missing from the holdout snapshot", file=sys.stderr)
        return 1

    print(f"holdout: {len(snapshot['queries'])} queries, {len(snapshot['corpus'])} postings")
    for name, row in rows.items():
        print(f"  {name:16} Recall@50 {row['recall_at_50']:.3f}  NDCG@10 {row['ndcg_at_10']:.3f}")

    failures = []
    if explained["ndcg_at_10"] < NDCG_FLOOR:
        failures.append(f"NDCG@10 {explained['ndcg_at_10']:.3f} under floor {NDCG_FLOOR}")
    if explained["recall_at_50"] < RECALL_FLOOR:
        failures.append(f"Recall@50 {explained['recall_at_50']:.3f} under floor {RECALL_FLOOR}")

    if failures:
        for failure in failures:
            print(f"gate FAILED: {failure}", file=sys.stderr)
        return 1
    print("gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
