"""NDJSON progress-stream helpers.

A stage is a plain function `fn(report) -> dict` that runs in a worker thread and calls
`report(pct, msg)`. The stream yields `{"type":"progress",...}` lines, then exactly one
`{"type":"result",...}` or `{"type":"error",...}` line. A GPU stage that has to queue for the
GPU lock first yields `{"type":"progress","msg":"waiting for GPU",...}`.
"""

import json
import logging
import math
from collections.abc import AsyncIterator, Callable
from typing import Any

import anyio
import anyio.from_thread
import anyio.to_thread
import torch
from fastapi.responses import StreamingResponse

from img2print.core.gpu import busy, gpu_job, vram_info
from img2print.core.logs import timed

log = logging.getLogger(__name__)

NDJSON = "application/x-ndjson"
Report = Callable[[float, str], None]
Stage = Callable[[Report], dict[str, Any]]


def ndjson_response(stage: str, fn: Stage, *, gpu: bool = False) -> StreamingResponse:
    """Run fn in a worker thread (under the GPU lock if gpu=True) and stream its events."""
    return StreamingResponse(stream_events(stage, fn, gpu=gpu), media_type=NDJSON)


async def stream_events(stage: str, fn: Stage, *, gpu: bool = False) -> AsyncIterator[bytes]:
    send, receive = anyio.create_memory_object_stream[dict[str, Any]](math.inf)

    def report(pct: float, msg: str) -> None:
        event = {"type": "progress", "stage": stage, "pct": pct, "msg": msg}
        anyio.from_thread.run_sync(send.send_nowait, event)

    async def run() -> None:
        async with send:
            try:
                if gpu:
                    if busy():
                        await send.send(
                            {
                                "type": "progress",
                                "stage": stage,
                                "pct": 0.0,
                                "msg": "waiting for GPU",
                            }
                        )
                    async with gpu_job(stage):
                        result = await anyio.to_thread.run_sync(fn, report)
                else:
                    with timed(stage):
                        result = await anyio.to_thread.run_sync(fn, report)
                event = {"type": "result", "stage": stage, "data": result}
            except Exception as exc:
                log.exception("stage %s failed", stage)
                event = error_event(stage, exc)
            await send.send(event)

    async with anyio.create_task_group() as tg, receive:
        tg.start_soon(run)
        async for event in receive:
            yield (json.dumps(event, default=str) + "\n").encode()


def error_event(stage: str, exc: Exception) -> dict[str, Any]:
    if isinstance(exc, torch.OutOfMemoryError):
        return {
            "type": "error",
            "stage": stage,
            "code": "gpu_oom",
            "message": str(exc),
            "vram": vram_info(),
        }
    code = "invalid_input" if isinstance(exc, ValueError) else "internal_error"
    return {"type": "error", "stage": stage, "code": code, "message": str(exc)}
