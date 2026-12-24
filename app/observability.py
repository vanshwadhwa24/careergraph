"""Structured logs and a small metrics endpoint.

One JSON line per request with a request id, latency and status, plus counters
in Prometheus text format. Enough to answer "what happened and how slow was it"
without pulling in a full tracing stack.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict
from threading import Lock

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

COUNTERS: dict[tuple[str, str, int], int] = defaultdict(int)
LATENCIES: dict[str, float] = defaultdict(float)
_LOCK = Lock()

REQUEST_ID_HEADER = "x-request-id"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("request_id", "method", "path", "status", "duration_ms"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)


def record_request(method: str, path: str, status: int, duration_ms: float) -> None:
    with _LOCK:
        COUNTERS[(method, path, status)] += 1
        LATENCIES[path] += duration_ms


def render_metrics() -> str:
    lines = [
        "# HELP careergraph_requests_total Requests by method, path and status.",
        "# TYPE careergraph_requests_total counter",
    ]
    with _LOCK:
        for (method, path, status), count in sorted(COUNTERS.items()):
            lines.append(
                f'careergraph_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
            )
        lines.append("# HELP careergraph_request_duration_ms_total Cumulative request time per path.")
        lines.append("# TYPE careergraph_request_duration_ms_total counter")
        for path, total in sorted(LATENCIES.items()):
            lines.append(f'careergraph_request_duration_ms_total{{path="{path}"}} {total:.1f}')
    return "\n".join(lines) + "\n"


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, logger: logging.Logger | None = None):
        super().__init__(app)
        self.logger = logger or logging.getLogger("careergraph.request")

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = (time.perf_counter() - started) * 1000
            record_request(request.method, request.url.path, 500, duration_ms)
            self.logger.exception(
                "request failed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": 500,
                    "duration_ms": round(duration_ms, 1),
                },
            )
            raise
        duration_ms = (time.perf_counter() - started) * 1000
        response.headers[REQUEST_ID_HEADER] = request_id
        record_request(request.method, request.url.path, response.status_code, duration_ms)
        self.logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round(duration_ms, 1),
            },
        )
        return response
