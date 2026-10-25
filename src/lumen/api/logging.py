"""Structured JSON logging with a request id on every line.

Each request gets an id, taken from ``X-Request-ID`` when the caller sends a
well-formed one and generated otherwise. It is kept in a context variable,
stamped on every log record emitted while the request is handled and echoed
in the response header, so an inspection can be traced from client to log.
Caller-supplied ids are restricted to a short safe alphabet so they cannot
inject content into logs.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse, Response

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
RESERVED = set(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line; fields passed with ``extra=`` are included."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        payload |= {k: v for k, v in record.__dict__.items() if k not in RESERVED and not k.startswith("_")}
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers = []
        logging.getLogger(name).propagate = True
    logging.getLogger("uvicorn.access").disabled = True


async def request_logging_middleware(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Assign the request id, time the request and log one line for it.

    An unexpected exception becomes a JSON 500 carrying the request id; the
    traceback goes to the log with the same id and never to the client.
    """
    supplied = request.headers.get("x-request-id", "")
    request_id = supplied if SAFE_ID.match(supplied) else uuid.uuid4().hex
    token = request_id_var.set(request_id)
    start = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception:
            logging.getLogger("lumen.http").exception("unhandled error")
            response = JSONResponse(status_code=500, content={"detail": "internal error", "request_id": request_id})
        response.headers["X-Request-ID"] = request_id
        logging.getLogger("lumen.http").info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - start) * 1000.0, 3),
            },
        )
        return response
    finally:
        request_id_var.reset(token)
