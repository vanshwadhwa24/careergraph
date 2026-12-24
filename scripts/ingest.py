"""Fetch job postings and store them: python -m scripts.ingest --limit 200."""

from __future__ import annotations

import argparse
import logging

from app.db import session_scope
from app.observability import configure_logging
from app.services.embeddings import get_embedder
from app.services.ingest import run_ingest

logger = logging.getLogger("careergraph.ingest")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest remote job postings from Remotive.")
    parser.add_argument("--limit", type=int, default=100, help="How many postings to request (max 500).")
    parser.add_argument("--source", default="remotive", help="Feed to ingest: remotive or jobicy.")
    parser.add_argument(
        "--full",
        action="store_true",
        help="The fetch was the source's whole catalogue, so missing postings may be closed.",
    )
    args = parser.parse_args()

    configure_logging()
    with session_scope() as session:
        stats = run_ingest(
            session, get_embedder(), limit=args.limit, source=args.source, full=args.full
        )
    logger.info(
        "ingest finished",
        extra={"fetched": stats.fetched, "inserted": stats.inserted, "updated": stats.updated, "skipped": stats.skipped},
    )
    print(
        f"source={args.source} fetched={stats.fetched} inserted={stats.inserted} updated={stats.updated} "
        f"skipped={stats.skipped} reopened={stats.reopened}"
    )
    if stats.lifecycle is not None:
        print(
            f"lifecycle: baseline={stats.lifecycle.baseline} guarded={stats.lifecycle.guarded} "
            f"staled={stats.lifecycle.staled} closed={stats.lifecycle.closed} "
            f"{stats.lifecycle.reason}"
        )


if __name__ == "__main__":
    main()
