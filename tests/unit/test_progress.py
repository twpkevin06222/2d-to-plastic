import json
from typing import Any

import httpx
import torch
from fastapi import FastAPI

from img2print.core.progress import NDJSON, Report, ndjson_response


async def run_stage(fn: Any, gpu: bool = False) -> tuple[str, list[dict[str, Any]]]:
    app = FastAPI()
    app.get("/run")(lambda: ndjson_response("test", fn, gpu=gpu))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.get("/run")
    return r.headers["content-type"], [json.loads(line) for line in r.text.splitlines()]


def finals(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] in ("result", "error")]


async def test_progress_then_exactly_one_result() -> None:
    def stage(report: Report) -> dict[str, Any]:
        report(10, "first")
        report(90, "second")
        return {"answer": 42}

    ctype, events = await run_stage(stage, gpu=True)
    assert ctype == NDJSON
    assert [e["type"] for e in events] == ["progress", "progress", "result"]
    assert events[0] == {"type": "progress", "stage": "test", "pct": 10, "msg": "first"}
    assert events[-1] == {"type": "result", "stage": "test", "data": {"answer": 42}}


async def test_exception_becomes_one_error_event() -> None:
    def stage(report: Report) -> dict[str, Any]:
        report(5, "starting")
        raise ValueError("bad mesh")

    _, events = await run_stage(stage)
    assert [e["type"] for e in events] == ["progress", "error"]
    assert finals(events) == [
        {"type": "error", "stage": "test", "code": "internal_error", "message": "bad mesh"}
    ]


async def test_cuda_oom_maps_to_gpu_oom() -> None:
    def stage(report: Report) -> dict[str, Any]:
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 9 GiB")

    _, events = await run_stage(stage, gpu=True)
    (err,) = finals(events)
    assert err["code"] == "gpu_oom"
    assert "out of memory" in err["message"]
    assert err["vram"] == {"available": False}
