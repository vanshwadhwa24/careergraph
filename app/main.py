"""FastAPI application factory."""

from __future__ import annotations

import logging

from fastapi import Depends, FastAPI
from fastapi.responses import PlainTextResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from . import __version__
from .api import admin, auth, conversations, jobs, profiles
from .db import get_session
from .observability import RequestLoggingMiddleware, configure_logging, render_metrics

logger = logging.getLogger("careergraph")


def create_app() -> FastAPI:
    configure_logging()
    app = FastAPI(
        title="CareerGraph",
        version=__version__,
        description="Job discovery and recommendation API: hybrid retrieval, explainable ranking, conversational agent.",
    )
    app.add_middleware(RequestLoggingMiddleware)

    app.include_router(auth.router)
    app.include_router(profiles.router)
    app.include_router(jobs.router)
    app.include_router(conversations.router)
    app.include_router(admin.router)

    @app.get("/health", tags=["ops"])
    def health(session: Session = Depends(get_session)) -> dict:
        try:
            session.execute(text("select 1"))
            database = "ok"
        except Exception as exc:  # pragma: no cover - exercised only when the DB is down
            logger.warning("health check failed: %s", exc)
            database = "unavailable"
        return {"status": "ok" if database == "ok" else "degraded", "database": database, "version": __version__}

    @app.get("/metrics", tags=["ops"], response_class=PlainTextResponse)
    def metrics() -> str:
        return render_metrics()

    return app


app = create_app()
