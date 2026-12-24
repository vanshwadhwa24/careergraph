"""Ranking metrics, implemented so a reader can check them by hand.

Recall@K and Precision@K treat a judgment as binary (grade > 0). NDCG@K uses
the graded judgment with 2^grade - 1 as the gain and log2(1 + rank) as the
discount, the standard formulation, so a "good" result at position one counts
more than an "ok" result at position one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Hashable


def recall_at_k(ranked: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[Hashable], relevant: set[Hashable], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(ranked[:k]) & relevant) / k


def dcg(gains: Sequence[float]) -> float:
    return sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))


def ndcg_at_k(ranked: Sequence[Hashable], grades: dict[Hashable, int], k: int) -> float:
    """Normalised discounted cumulative gain.

    The ideal ordering is the judged grades sorted descending, truncated to the
    number of relevant results the judgments actually hold, so a query with two
    relevant postings is not punished for having only two.
    """
    if not grades:
        return 0.0
    gains = [2 ** grades.get(item, 0) - 1 for item in ranked[:k]]
    ideal = sorted((2**grade - 1 for grade in grades.values()), reverse=True)[:k]
    ideal_dcg = dcg(ideal)
    if ideal_dcg == 0:
        return 0.0
    return dcg(gains) / ideal_dcg


def mrr(ranked: Sequence[Hashable], relevant: set[Hashable]) -> float:
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / position
    return 0.0


def mean(values: Sequence[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def overlap_at_k(left: Sequence[Any], right: Sequence[Any], k: int) -> float:
    """Share of the top-k two rankings agree on, as Jaccard of the two sets."""
    left_set, right_set = set(left[:k]), set(right[:k])
    if not left_set and not right_set:
        return 1.0
    return round(len(left_set & right_set) / len(left_set | right_set), 4)


def paired_bootstrap(
    left: Sequence[float], right: Sequence[float], *, iterations: int = 1000, seed: int = 7
) -> tuple[float, float, float]:
    """Mean difference and a 95% interval, resampling queries.

    Queries are the unit that varies, not results inside a query, so the
    resample is over queries and both configurations are scored on the same
    draw. A difference whose interval crosses zero is not a difference.
    """
    if len(left) != len(right) or not left:
        raise ValueError("paired samples must be the same non-empty length")
    import random

    rng = random.Random(seed)
    size = len(left)
    deltas = []
    for _ in range(iterations):
        total = 0.0
        for _ in range(size):
            index = rng.randrange(size)
            total += left[index] - right[index]
        deltas.append(total / size)
    deltas.sort()
    low = deltas[int(0.025 * iterations)]
    high = deltas[max(0, int(0.975 * iterations) - 1)]
    observed = sum(a - b for a, b in zip(left, right)) / size
    return round(observed, 4), round(low, 4), round(high, 4)
