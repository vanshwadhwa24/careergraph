"""Judged queries: the file the harness measures against.

One JSON object per line:

    {"query_id": "q01", "query": "python backend remote",
     "judgments": [{"job_id": "…", "grade": 2}, ...]}

Grades are 0 to 3: 0 not relevant (or unjudged), 1 marginal, 2 relevant,
3 the posting the query was written for. A judged file records the corpus it
was judged against, because judgments against job ids from a different corpus
measure nothing.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class JudgedQuery:
    query_id: str
    query: str
    grades: dict[uuid.UUID, int] = field(default_factory=dict)
    intent: str = "unspecified"

    @property
    def relevant(self) -> set[uuid.UUID]:
        return {job_id for job_id, grade in self.grades.items() if grade > 0}


def load_judged(path: str | Path) -> list[JudgedQuery]:
    queries: list[JudgedQuery] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        payload = json.loads(line)
        queries.append(
            JudgedQuery(
                query_id=payload["query_id"],
                query=payload["query"],
                grades={
                    uuid.UUID(judgment["job_id"]): int(judgment.get("grade", 1))
                    for judgment in payload.get("judgments", [])
                },
                intent=payload.get("intent", "unspecified"),
            )
        )
    return queries


def template(queries: list[str], corpus: list[dict]) -> str:
    """A blank judging sheet: one line per query, ready to be graded by hand."""
    lines = []
    for index, query in enumerate(queries, start=1):
        lines.append(
            json.dumps(
                {
                    "query_id": f"q{index:02d}",
                    "query": query,
                    "corpus": [{"job_id": job["id"], "title": job["title"]} for job in corpus],
                    "judgments": [],
                }
            )
        )
    return "\n".join(lines) + "\n"
