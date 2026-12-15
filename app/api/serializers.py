from __future__ import annotations

import uuid

from ..schemas import FactorOut, JobOut, MatchOut
from ..services.ranking import ScoredJob


def match_out(scored: ScoredJob, saved_ids: set[uuid.UUID], dismissed_ids: set[uuid.UUID]) -> MatchOut:
    return MatchOut(
        job=JobOut.model_validate(scored.job),
        score=round(scored.score, 4),
        semantic_similarity=scored.semantic_similarity,
        factors=[
            FactorOut(name=factor.name, contribution=round(factor.contribution, 4), detail=factor.detail)
            for factor in scored.factors
        ],
        gaps=scored.gaps,
        saved=scored.job.id in saved_ids,
        dismissed=scored.job.id in dismissed_ids,
    )
