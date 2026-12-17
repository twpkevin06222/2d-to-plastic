"""JSON-lines logging with a per-request id, request logs, and stage timings with peak VRAM."""

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

import torch
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from img2print.config import get_settings

GIB = 1024**3
request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

# LogRecord attributes, and uvicorn's color_message (the msg again, with terminal colours)
_STANDARD = set(vars(logging.makeLogRecord({}))) | {
    "message",
    "asctime",
    "taskName",
    "color_message",
}


class JsonFormatter(logging.Formatter):
    """One JSON object per line: ts, level, logger, msg, request_id, then any `extra` fields."""

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if rid := request_id.get():
            out["request_id"] = rid
        out |= {k: v for k, v in vars(record).items() if k not in _STANDARD}
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def setup_logging() -> None:
    """Route the root logger and uvicorn's loggers through one JSON (or plain text) handler.

    Called on app import, which uvicorn does after configuring its own logging."""
    s = get_settings()
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter()
        if s.log_format == "json"
        else logging.Formatter("%(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(s.log_level.upper())
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = []
        lg.propagate = True
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)  # RequestLog replaces it


class RequestLog:
    """ASGI middleware: a request id (the client's X-Request-ID, else a new one) in every log
    line of the request, echoed in the response, and one log line per request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.log = logging.getLogger("img2print.request")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = dict(scope["headers"]).get(b"x-request-id", b"").decode()[:64]
        rid = given or uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        status = 500
        t0 = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"] = [*message.get("headers", []), (b"x-request-id", rid.encode())]
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            if scope["path"] not in ("/api/health", "/api/models/status"):  # polled every few s
                self.log.info(
                    "request",
                    extra={
                        "method": scope["method"],
                        "path": scope["path"],
                        "status": status,
                        "ms": round((time.perf_counter() - t0) * 1000, 1),
                    },
                )
            request_id.reset(token)


@contextmanager
def timed(stage: str, gpu: bool = False) -> Iterator[None]:
    """Log the stage's wall time, and with gpu=True its peak allocated VRAM."""
    cuda = gpu and torch.cuda.is_available()
    dev = torch.device(get_settings().device)
    if cuda:
        torch.cuda.init()  # type: ignore[no-untyped-call]  # resetting stats before init raises
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    ok = False
    try:
        yield
        ok = True
    finally:
        fields: dict[str, Any] = {
            "stage": stage,
            "seconds": round(time.perf_counter() - t0, 2),
            "ok": ok,
        }
        if cuda:
            fields["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(dev) / GIB, 2)
        logging.getLogger("img2print.stage").info("stage", extra=fields)
