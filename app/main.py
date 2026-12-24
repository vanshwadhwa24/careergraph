"""FastAPI application factory."""

from __future__ import annotations

import logging

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from . import __version__
from .api import admin, auth, conversations, jobs, memory, profiles
from .db import get_session
from .observability import RequestLoggingMiddleware, configure_logging, render_metrics

logger = logging.getLogger("careergraph")


PROBLEM_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
}


def problem(
    request: Request,
    status_code: int,
    detail: str,
    *,
    headers: dict | None = None,
    extra: dict | None = None,
) -> JSONResponse:
    """RFC 9457 problem details, with a stable code and the request id."""
    code = PROBLEM_CODES.get(status_code, "error")
    body = {
        "type": "about:blank",
        "title": code.replace("_", " ").capitalize(),
        "status": status_code,
        "detail": detail,
        "code": code,
        "request_id": getattr(request.state, "request_id", None),
    }
    if extra:
        body.update(extra)
    return JSONResponse(
        status_code=status_code,
        media_type="application/problem+json",
        content=body,
        headers=headers,
    )


def create_app() -> FastAPI:
    configure_logging()
    app = FastAPI(
        title="CareerGraph",
        version=__version__,
        description="Job discovery and recommendation API: hybrid retrieval, explainable ranking, conversational agent.",
    )
    app.add_middleware(RequestLoggingMiddleware)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return problem(request, exc.status_code, str(exc.detail), headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return problem(request, 422, "Request validation failed", extra={"errors": exc.errors()})

    app.include_router(auth.router)
    app.include_router(profiles.router)
    app.include_router(jobs.router)
    app.include_router(conversations.router)
    app.include_router(memory.router)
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
