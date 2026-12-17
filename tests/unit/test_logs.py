import json
import logging

import httpx
import pytest

from img2print.api.app import app, preload_names
from img2print.core.logs import JsonFormatter, request_id, timed
from img2print.core.models import ModelManager


def test_json_line_has_request_id_and_extra_fields() -> None:
    token = request_id.set("abc123")
    try:
        rec = logging.makeLogRecord(
            {"name": "x", "levelname": "INFO", "msg": "stage", "seconds": 1.5}
        )
        line = json.loads(JsonFormatter().format(rec))
    finally:
        request_id.reset(token)
    assert line["msg"] == "stage" and line["request_id"] == "abc123" and line["seconds"] == 1.5
    assert {"ts", "level", "logger"} <= set(line)


class Lines(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[dict[str, object]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(json.loads(JsonFormatter().format(record)))


@pytest.fixture
def lines() -> list[dict[str, object]]:
    h = Lines()
    logging.getLogger().addHandler(h)
    yield h.lines
    logging.getLogger().removeHandler(h)


async def test_request_id_is_echoed_and_logged_with_the_stage(
    lines: list[dict[str, object]],
) -> None:
    glb = b"glTF" + (2).to_bytes(4, "little") + (12).to_bytes(4, "little")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.post(
            "/api/postprocess", files={"glb": ("m.glb", glb)}, headers={"X-Request-ID": "req-1"}
        )
        assert r.status_code == 422  # a header-only GLB has no triangles
        assert r.headers["x-request-id"] == "req-1"
        r2 = await c.get("/api/health")
        assert len(r2.headers["x-request-id"]) == 12  # generated
    stage = next(x for x in lines if x["msg"] == "stage")
    assert (
        stage["request_id"] == "req-1" and stage["stage"] == "postprocess" and stage["ok"] is False
    )
    req = next(x for x in lines if x["msg"] == "request")
    assert req == req | {
        "request_id": "req-1",
        "method": "POST",
        "path": "/api/postprocess",
        "status": 422,
    }


def test_timed_logs_seconds(lines: list[dict[str, object]]) -> None:
    with timed("export"):
        pass
    (line,) = [x for x in lines if x["msg"] == "stage"]
    assert line["stage"] == "export" and line["ok"] is True and isinstance(line["seconds"], float)
    assert "peak_vram_gb" not in line  # CPU stage


def test_preload_stays_within_budget_and_never_evicts() -> None:
    mm = ModelManager(budget_gb=28)
    for name, gb in [("sam3", 4.2), ("matting", 5.0), ("d3d", 22.8), ("p3sam", 12.3)]:
        mm.register(name, lambda n=name: n, est_vram_gb=gb)
    assert mm.preload(["sam3", "matting", "d3d", "p3sam"]) == ["sam3", "matting", "p3sam"]
    assert [m["name"] for m in mm.status()["models"] if m["loaded"]] == ["sam3", "matting", "p3sam"]


def test_preload_names_rejects_unknown_stage() -> None:
    assert preload_names("") == []
    with pytest.raises(ValueError, match="unknown stage"):
        preload_names("segment,texture")
