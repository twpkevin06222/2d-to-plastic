import base64
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

from img2print.api.app import app

IMAGES = Path(__file__).parents[1] / "fixtures/images"


def result(r: httpx.Response) -> dict[str, Any]:
    assert r.status_code == 200, r.text
    *progress, last = [json.loads(line) for line in r.text.splitlines()]
    assert all(e["type"] == "progress" for e in progress)
    assert last["type"] == "result", last
    data: dict[str, Any] = last["data"]
    return data


@pytest.mark.gpu
async def test_photo_to_bambu_3mf_over_http() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=None) as c:
        image = (IMAGES / "rubber_duck.jpg").read_bytes()
        r = await c.post("/api/segment", files={"image": ("duck.jpg", image)})  # auto
        assert r.status_code == 200, r.text
        cutout = base64.b64decode(r.json()["cutout_png"])

        opts = json.dumps({"resolution": 512, "seed": 42})
        r = await c.post(
            "/api/generate", files={"view_front": ("c.png", cutout)}, data={"options": opts}
        )
        mesh = base64.b64decode(result(r)["glb"])

        opts = json.dumps({"target_height_mm": 80})
        r = await c.post("/api/postprocess", files={"glb": ("m.glb", mesh)}, data={"options": opts})
        assert r.status_code == 200, r.text
        printable = base64.b64decode(r.json()["glb"])

        opts = json.dumps({"mode": "auto", "seed": 42})
        r = await c.post("/api/parts", files={"glb": ("p.glb", printable)}, data={"options": opts})
        parts = result(r)
        assert len(parts["parts"]) >= 1

        opts = json.dumps({"fmt": "bambu_3mf", "colors": {"0": "#F5C518"}})
        glb = base64.b64decode(parts["glb"])
        r = await c.post("/api/export", files={"glb": ("parts.glb", glb)}, data={"options": opts})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "model/3mf"
    project = zipfile.ZipFile(io.BytesIO(r.content)).read("Metadata/project_settings.config")
    assert json.loads(project)["filament_colour"][0] == "#F5C518"
