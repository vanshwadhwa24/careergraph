from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, status
from sqlalchemy.orm import Session

from ..db import get_session, session_scope
from ..schemas import IngestRequest
from ..security import require_admin
from ..services.embeddings import get_embedder
from ..services.ingest import run_ingest

router = APIRouter(prefix="/admin", tags=["admin"])


def _ingest_in_background(limit: int) -> None:
    with session_scope() as session:
        run_ingest(session, get_embedder(), limit=limit)


@router.post(
    "/ingest",
    response_model=None,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_admin)],
)
def ingest(
    payload: IngestRequest,
    background_tasks: BackgroundTasks,
    background: bool = True,
    session: Session = Depends(get_session),
):
    if background:
        background_tasks.add_task(_ingest_in_background, payload.limit)
        return {"status": "queued"}
    stats = run_ingest(session, get_embedder(), limit=payload.limit)
    session.commit()
    return {
        "status": "done",
        "fetched": stats.fetched,
        "inserted": stats.inserted,
        "updated": stats.updated,
        "skipped": stats.skipped,
    }
