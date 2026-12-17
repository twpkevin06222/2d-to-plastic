"""HTTP layer with the stage functions replaced by fast fakes."""

import asyncio
import base64
import io
import json
import struct
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from PIL import Image

from img2print.api import routes
from img2print.api.app import app
from img2print.config import get_settings
from img2print.core import gpu
from img2print.stages.consistency import ConsistencyResult
from img2print.stages.export_3mf import ExportResult
from img2print.stages.generate import GenerateResult
from img2print.stages.parts import PartsResult
from img2print.stages.postprocess import PostprocessResult
from img2print.stages.segment import Candidate, SegmentResult

GLB = struct.pack("<4sII", b"glTF", 2, 12)  # header-only GLB; the fakes never parse it
OUT_GLB = struct.pack("<4sII", b"glTF", 2, 12) + b"out"


def png(mode: str = "RGBA", fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (4, 4)).save(buf, fmt)
    return buf.getvalue()


def parts_result() -> PartsResult:
    return PartsResult(OUT_GLB, [{"id": 0, "faces": 1}], [0], {"n_parts": 1})


SEGMENT_CALLS: list[bool] = []  # hard_edge of each fake segment call
GENERATE_CALLS: list[tuple[list[str], dict[str, Any]]] = []  # (views, kwargs) per generate call


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    monkeypatch.setenv("IMG2PRINT_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("IMG2PRINT_MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()

    def generate(views: dict[str, Image.Image], report: Any, **kw: Any) -> GenerateResult:
        report(0.1, "sampling")
        report(0.9, "decoding")
        GENERATE_CALLS.append((sorted(views), kw))
        return GenerateResult(OUT_GLB, {"faces": 1, "generator": kw["generator"]})

    def check(glb: bytes, masks: dict[str, Image.Image]) -> ConsistencyResult:
        view = {"iou": 0.9, "verdict": "ok", "overlay_png": png()}
        views = {k: view | ({"swapped_iou": 0.5} if k in ("left", "right") else {}) for k in masks}
        return ConsistencyResult(views, "ok", None)

    def segment_parts(glb: bytes, mode: str, **kw: Any) -> PartsResult:
        kw["report"](0.5, "finding parts")
        return parts_result()

    monkeypatch.setattr(
        routes,
        "segment",
        lambda img, prompt, report, hard_edge: (
            SEGMENT_CALLS.append(hard_edge)
            or SegmentResult(
                png(), png("L"), [Candidate(png("L"), 0.9)], 0, (0, 0, 4, 4), 1.0, {"width": 4}
            )
        ),
    )
    monkeypatch.setattr(routes, "generate", generate)
    monkeypatch.setattr(routes.consistency, "check", check)
    GENERATE_CALLS.clear()
    monkeypatch.setattr(
        routes.pp, "postprocess", lambda glb, opts, report: PostprocessResult(OUT_GLB, {"ok": 1})
    )
    monkeypatch.setattr(routes, "segment_parts", segment_parts)
    monkeypatch.setattr(routes, "merge_parts", lambda glb, ids: parts_result())
    monkeypatch.setattr(routes, "reassign", lambda glb, faces, part: parts_result())
    monkeypatch.setattr(
        routes, "export", lambda glb, *a: ExportResult(b"3MF!", "3mf", ["4 slots"], {"parts": 1})
    )
    yield
    get_settings.cache_clear()


async def post(
    path: str, file: bytes, options: dict[str, Any] | str | None = None, **kw: Any
) -> httpx.Response:
    data = (
        {}
        if options is None
        else {"options": options if isinstance(options, str) else json.dumps(options)}
    )
    field = {"/api/generate": "view_front", "/api/segment": "image", "/api/preprocess": "image"}
    field = field.get(path, "glb")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        return await c.post(path, files={field: ("in", file)}, data=data, **kw)


async def post_edit(image: bytes, mask: bytes, options: dict[str, Any]) -> httpx.Response:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        files = {"image": ("in", image), "mask": ("mask.png", mask)}
        return await c.post(
            "/api/segment/apply-mask", files=files, data={"options": json.dumps(options)}
        )


def gray(size: tuple[int, int], box: tuple[int, int, int, int]) -> bytes:
    """A white-on-black mask PNG."""
    img = Image.new("L", size)
    img.paste(255, box)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def events(r: httpx.Response) -> list[dict[str, Any]]:
    assert r.headers["content-type"] == "application/x-ndjson"
    return [json.loads(line) for line in r.text.splitlines()]


async def test_segment() -> None:
    r = await post("/api/segment", png("RGB", "JPEG"), {"text": "mug"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert base64.b64decode(body["cutout_png"]) == png()
    assert body["chosen"] == 0 and body["candidates"][0]["score"] == 0.9
    assert body["run_dir"] is None


async def test_segment_edit_builds_the_cutout_from_the_mask() -> None:
    photo = io.BytesIO()
    Image.new("RGB", (40, 30), (200, 30, 30)).save(photo, "JPEG")
    r = await post_edit(photo.getvalue(), gray((40, 30), (10, 5, 30, 25)), {"hard_edge": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["bbox"] == [10, 5, 30, 25]
    cut = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["cutout_png"]))))
    assert cut.shape == (518, 518, 4) and set(np.unique(cut[..., 3])) == {0, 255}


async def test_segment_edit_rejects_a_mask_of_the_wrong_size_or_type() -> None:
    photo = png("RGB", "JPEG")  # 4 x 4
    r = await post_edit(photo, gray((5, 4), (0, 0, 2, 2)), {})
    assert r.status_code == 422 and "mask is 5x4" in r.json()["detail"]["message"]
    r = await post_edit(photo, gray((4, 4), (0, 0, 0, 0)), {})
    assert r.status_code == 422 and "empty" in r.json()["detail"]["message"]
    assert (await post_edit(photo, b"not a png", {})).status_code == 415


async def test_apply_mask_mattes_the_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    from img2print.adapters import matting

    monkeypatch.setattr(matting, "refine", lambda image, m: np.full(m.shape, 0.5, np.float32))
    photo = io.BytesIO()
    Image.new("RGB", (40, 30)).save(photo, "PNG")
    r = await post_edit(photo.getvalue(), gray((40, 30), (5, 5, 35, 25)), {"matte_edge": True})
    assert r.status_code == 200, r.text
    cut = np.asarray(Image.open(io.BytesIO(base64.b64decode(r.json()["cutout_png"]))))
    assert (cut[..., 3] == 128).any()


async def test_segment_passes_hard_edge() -> None:
    SEGMENT_CALLS.clear()
    await post("/api/segment", png("RGB", "JPEG"), {"text": "mug"})
    await post("/api/segment", png("RGB", "JPEG"), {"text": "mug", "hard_edge": True})
    assert SEGMENT_CALLS == [False, True]


async def test_generate_streams_progress_then_result() -> None:
    r = await post("/api/generate", cutout_png(), {"resolution": 1024, "seed": 7})
    ev = events(r)
    assert [e["type"] for e in ev] == ["progress", "progress", "result"]
    assert [e["msg"] for e in ev[:2]] == ["sampling", "decoding"]
    assert base64.b64decode(ev[-1]["data"]["glb"]) == OUT_GLB
    assert ev[-1]["data"]["consistency"] is None  # single view: nothing to cross-check
    views, kw = GENERATE_CALLS[-1]
    assert views == ["front"] and kw["generator"] == "direct3d_s2"
    assert (kw["resolution"], kw["steps"], kw["guidance"], kw["seed"]) == (1024, 50, None, 7)


async def test_postprocess() -> None:
    r = await post("/api/postprocess", GLB, {"target_height_mm": 80})
    assert r.status_code == 200, r.text
    assert r.json()["report"] == {"ok": 1}


async def test_parts_stream() -> None:
    ev = events(await post("/api/parts", GLB, {"mode": "auto"}))
    assert [e["type"] for e in ev] == ["progress", "result"]
    assert ev[-1]["data"]["parts"] == [{"id": 0, "faces": 1}]


@pytest.mark.parametrize(("path", "options"), [
    ("/api/parts/merge", {"part_ids": [0, 1]}),
    ("/api/parts/reassign", {"face_ids": [3], "part_id": 1}),
])  # fmt: skip
async def test_parts_edits(path: str, options: dict[str, Any]) -> None:
    r = await post(path, GLB, options)
    assert r.status_code == 200, r.text
    assert base64.b64decode(r.json()["glb"]) == OUT_GLB


async def test_export_is_a_download() -> None:
    r = await post("/api/export", GLB, {"colors": {"0": "#F5C518"}, "fmt": "bambu_3mf"})
    assert r.status_code == 200
    assert r.content == b"3MF!"
    assert r.headers["content-type"] == "model/3mf"
    assert r.headers["content-disposition"] == 'attachment; filename="model.3mf"'
    assert json.loads(r.headers["x-export-warnings"]) == ["4 slots"]


async def test_upload_over_limit_is_413() -> None:
    big = GLB + b"\0" * 2**20  # just over the 1 MB test limit
    assert (await post("/api/postprocess", big)).status_code == 413
    huge = GLB + b"\0" * 3 * 2**20  # rejected on Content-Length before parsing
    assert (await post("/api/postprocess", huge)).status_code == 413


@pytest.mark.parametrize("bad", [b"", b"PK\x03\x04 a zip", struct.pack("<4sII", b"glTF", 2, 99)])
async def test_bad_glb_is_415(bad: bytes) -> None:
    for path in ("/api/postprocess", "/api/parts", "/api/export"):
        assert (await post(path, bad)).status_code == 415


async def test_bad_image_is_415() -> None:
    assert (await post("/api/segment", b"GIF89a....")).status_code == 415
    assert (await post("/api/generate", png(fmt="GIF"))).status_code == 415


@pytest.mark.parametrize("options", ["not json", {"resolution": 768}, {"bogus": 1}])
async def test_bad_options_are_422(options: Any) -> None:
    assert (await post("/api/generate", cutout_png(), options)).status_code == 422


@pytest.mark.parametrize(("exc", "code"), [
    (RuntimeError("boom"), "internal_error"),
    (ValueError("input must be RGBA"), "invalid_input"),
])  # fmt: skip
async def test_stage_exception_is_error_event(
    exc: Exception, code: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(img: Any, report: Any, **kw: Any) -> None:
        report(0.1, "sampling")
        raise exc

    monkeypatch.setattr(routes, "generate", failing)
    ev = events(await post("/api/generate", cutout_png()))
    assert [e["type"] for e in ev] == ["progress", "error"]
    assert ev[-1]["code"] == code and ev[-1]["message"] == str(exc)


async def test_json_stage_value_error_is_422(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*a: Any) -> None:
        raise ValueError("need two or more existing part ids")

    monkeypatch.setattr(routes, "merge_parts", failing)
    r = await post("/api/parts/merge", GLB, {"part_ids": [0, 9]})
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "invalid_input"


async def test_busy_gpu_queues_with_waiting_event(monkeypatch: pytest.MonkeyPatch) -> None:
    lock = asyncio.Lock()
    monkeypatch.setattr(gpu, "_gpu_lock", lock)
    await lock.acquire()
    request = asyncio.create_task(post("/api/generate", cutout_png()))
    await asyncio.sleep(0.1)
    assert not request.done()  # queued, not rejected
    lock.release()
    ev = events(await request)
    assert ev[0] == {"type": "progress", "stage": "generate", "pct": 0.0, "msg": "waiting for GPU"}
    assert [e["type"] for e in ev] == ["progress", "progress", "progress", "result"]


async def test_save_outputs_into_one_run_folder(tmp_path: Path) -> None:
    opts = {"save_outputs": True, "run_id": "duck-1"}
    seg = await post("/api/segment", png("RGB", "JPEG"), opts)
    gen = events(await post("/api/generate", cutout_png(), opts))[-1]["data"]
    exp = await post("/api/export", GLB, opts)
    run = tmp_path / "out" / "duck-1"
    assert seg.json()["run_dir"] == gen["run_dir"] == exp.headers["x-run-dir"] == str(run)
    assert sorted(p.name for p in run.iterdir()) == [
        "export_input.glb", "export_meta.json", "export_model.3mf", "export_options.json",
        "generate_mesh.glb", "generate_meta.json", "generate_options.json",
        "segment_cutout.png", "segment_input.jpg", "segment_mask.png", "segment_meta.json",
        "segment_options.json", "views",
    ]  # fmt: skip
    assert (run / "views/front/generate_input.png").read_bytes() == cutout_png()
    assert json.loads((run / "generate_options.json").read_text())["run_id"] == "duck-1"
    assert (run / "generate_mesh.glb").read_bytes() == OUT_GLB


async def test_run_id_cannot_escape_output_dir() -> None:
    r = await post("/api/postprocess", GLB, {"save_outputs": True, "run_id": "../x"})
    assert r.status_code == 422


async def test_cors_only_for_vite_dev_server() -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        for origin, allowed in [("http://localhost:5173", True), ("http://evil.test", False)]:
            r = await c.options(
                "/api/export",
                headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
            )
            assert (r.headers.get("access-control-allow-origin") == origin) == allowed


async def test_openapi_documents_ndjson_events() -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        spec = (await c.get("/openapi.json")).json()
        assert (await c.get("/docs")).status_code == 200
    content = spec["paths"]["/api/parts"]["post"]["responses"]["200"]["content"]
    refs = {v["$ref"] for v in content["application/x-ndjson"]["schema"]["oneOf"]}
    assert refs == {
        f"#/components/schemas/{n}" for n in ("ProgressEvent", "PartsResultEvent", "ErrorEvent")
    }
    assert {"ProgressEvent", "ErrorEvent", "PartsData", "SegmentOptions"} <= set(
        spec["components"]["schemas"]
    )


def cutout_png(alpha: int = 255) -> bytes:
    a = np.zeros((32, 32, 4), np.uint8)
    a[8:24, 8:24] = (150, 90, 40, alpha)
    a[8:24, 16:24, :3] = (230, 230, 225)
    buf = io.BytesIO()
    Image.fromarray(a, "RGBA").save(buf, "PNG")
    return buf.getvalue()


async def test_preprocess_classical_returns_json() -> None:
    r = await post("/api/preprocess", cutout_png(), {"mode": "shading_classical"})
    assert r.status_code == 200, r.text
    body = r.json()
    out = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["rgba_png"]))))
    assert out.shape == (32, 32, 4) and body["clusters_png"] and body["shading_png"]
    assert body["meta"]["options_hash"] and body["run_dir"] is None


@pytest.mark.parametrize("image", [cutout_png(alpha=0), png("RGB", "JPEG")])
async def test_preprocess_needs_alpha(image: bytes) -> None:
    r = await post("/api/preprocess", image, {"mode": "shading_classical"})
    assert r.status_code == 422 and "alpha" in r.text


async def test_preprocess_model_mode_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes.intrinsic, "available", lambda: True)
    monkeypatch.setattr(routes.intrinsic, "shading", lambda img: np.ones((32, 32), np.float32))
    ev = events(await post("/api/preprocess", cutout_png(), {"mode": "shading_model"}))
    assert {e["type"] for e in ev[:-1]} == {"progress"} and ev[-1]["type"] == "result"
    assert ev[-1]["stage"] == "preprocess" and ev[-1]["data"]["rgba_png"]


async def test_preprocess_model_mode_needs_the_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes.intrinsic, "available", lambda: False)
    r = await post("/api/preprocess", cutout_png(), {"mode": "shading_model"})
    assert r.status_code == 422


async def test_preprocess_saves_cutout_and_preprocessed_and_generate_records_input(
    tmp_path: Path,
) -> None:
    opts = {"save_outputs": True, "run_id": "pre-1"}
    pre = (await post("/api/preprocess", cutout_png(), opts | {"mode": "shading_classical"})).json()
    gen_opts = opts | {"input_variant": "shading_classical", "preprocess_hash": "abc"}
    gen = events(await post("/api/generate", base64.b64decode(pre["rgba_png"]), gen_opts))
    run = tmp_path / "out" / "pre-1"
    names = {p.name for p in run.iterdir()}
    assert {
        "preprocess_input.png",
        "preprocess_preprocessed.png",
        "preprocess_shading.png",
    } <= names
    assert (run / "preprocess_input.png").read_bytes() == cutout_png()
    meta = gen[-1]["data"]["meta"]
    assert meta["input_variant"] == {"front": "shading_classical"}
    assert meta["preprocess_hash"] == "abc"
    saved = json.loads((run / "generate_options.json").read_text())
    assert saved["input_variant"] == "shading_classical"


async def post_views(views: dict[str, bytes], options: dict[str, Any] | None = None, **kw: Any):
    files = {f"view_{k}": (f"{k}.png", v) for k, v in views.items()}
    data = {"options": json.dumps(options or {})}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        return await c.post(kw.pop("path", "/api/generate"), files=files, data=data, **kw)


@pytest.mark.parametrize(
    "names",
    [["front"], ["front", "back"], ["front", "left", "back"], ["front", "left", "back", "right"]],
)
async def test_generate_with_1_to_4_views(names: list[str]) -> None:
    ev = events(await post_views(dict.fromkeys(names, cutout_png()), {"seed": 3}))
    assert ev[-1]["type"] == "result", ev[-1]
    views, kw = GENERATE_CALLS[-1]
    assert views == sorted(names)
    assert kw["generator"] == ("direct3d_s2" if len(names) == 1 else "hunyuan3d_2mv")
    data = ev[-1]["data"]
    if len(names) == 1:
        assert data["consistency"] is None
    else:
        assert set(data["consistency"]["views"]) == set(names)
        assert data["consistency"]["verdict"] == "ok"
        assert base64.b64decode(data["consistency"]["views"]["front"]["overlay_png"]) == png()
        assert "checking the views against the mesh" in [e.get("msg") for e in ev]
    assert data["meta"]["input_variant"] == dict.fromkeys(names, "cutout")


async def test_generate_without_front_is_422() -> None:
    r = await post_views({"left": cutout_png(), "back": cutout_png()})
    assert r.status_code == 422


async def test_direct3d_with_several_views_is_422() -> None:
    r = await post_views(
        {"front": cutout_png(), "left": cutout_png()}, {"generator": "direct3d_s2"}
    )
    assert r.status_code == 422 and "takes one image" in r.text
    r = await post_views({"front": cutout_png()}, {"generator": "hunyuan3d_2mv"})
    assert (
        events(r)[-1]["type"] == "result" and GENERATE_CALLS[-1][1]["generator"] == "hunyuan3d_2mv"
    )


async def test_generate_view_with_empty_alpha_is_422() -> None:
    r = await post_views({"front": cutout_png(), "back": cutout_png(alpha=0)})
    assert r.status_code == 422 and "back" in r.text


async def test_multiview_saves_every_view(tmp_path: Path) -> None:
    opts = {"save_outputs": True, "run_id": "mv-1"}
    for view in ("front", "left"):
        await post("/api/segment", png("RGB", "JPEG"), opts | {"view": view})
        await post(
            "/api/preprocess", cutout_png(), opts | {"view": view, "mode": "shading_classical"}
        )
    variants = {"front": "shading_classical", "left": "shading_classical"}
    ev = events(
        await post_views(
            {"front": cutout_png(), "left": cutout_png()}, opts | {"input_variant": variants}
        )
    )
    run = tmp_path / "out" / "mv-1"
    assert ev[-1]["data"]["run_dir"] == str(run)
    for view in ("front", "left"):
        names = {p.name for p in (run / "views" / view).iterdir()}
        assert {"segment_input.jpg", "segment_mask.png", "segment_cutout.png",
                "preprocess_preprocessed.png", "generate_input.png"} <= names  # fmt: skip
    assert {"generate_mesh.glb", "generate_consistency_front.png", "generate_consistency_left.png",
            "generate_consistency.json"} <= {p.name for p in run.iterdir()}  # fmt: skip
    saved = json.loads((run / "generate_consistency.json").read_text())
    assert saved["views"]["left"] == {"iou": 0.9, "verdict": "ok", "swapped_iou": 0.5}


async def test_consistency_endpoint() -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        files = {"glb": ("m.glb", GLB), "view_front": ("f.png", cutout_png()),
                 "view_right": ("r.png", cutout_png())}  # fmt: skip
        r = await c.post("/api/consistency", files=files)
        assert r.status_code == 200, r.text
        assert set(r.json()["views"]) == {"front", "right"}
        assert (await c.post("/api/consistency", files={"glb": ("m.glb", GLB)})).status_code == 422


async def test_views_check_warns_about_mismatched_masks() -> None:
    def box_png(w: int, h: int) -> bytes:
        a = np.zeros((64, 64, 4), np.uint8)
        a[32 - h // 2 : 32 + h // 2, 32 - w // 2 : 32 + w // 2] = 200
        buf = io.BytesIO()
        Image.fromarray(a, "RGBA").save(buf, "PNG")
        return buf.getvalue()

    r = await post_views(
        {"front": box_png(20, 40), "back": box_png(20, 40)}, path="/api/views/check"
    )
    assert r.status_code == 200 and r.json() == {"warnings": []}
    r = await post_views(
        {"front": box_png(20, 40), "back": box_png(60, 20)}, path="/api/views/check"
    )
    assert "front and back" in r.json()["warnings"][0]
