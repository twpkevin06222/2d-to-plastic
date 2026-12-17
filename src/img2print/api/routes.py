"""Stage endpoints. Stateless: each request carries its inputs; the only thing written is the
optional run folder (save_outputs), which is never read back."""

import base64
import io
import json
import logging
import struct
from collections.abc import Callable
from typing import Annotated, Any

import anyio.to_thread
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from PIL import Image
from pydantic import BaseModel, ValidationError

from img2print.adapters import intrinsic
from img2print.api import schemas as s
from img2print.config import get_settings
from img2print.core.gpu import gpu_job
from img2print.core.logs import timed
from img2print.core.outputs import OutputSaver
from img2print.core.progress import Report, error_event, ndjson_response
from img2print.stages import postprocess as pp
from img2print.stages.export_3mf import export
from img2print.stages.generate import generate
from img2print.stages.parts import PartsResult, merge_parts, reassign, segment_parts
from img2print.stages.preprocess import preprocess
from img2print.stages.segment import SegmentPrompt, cutout_from_mask, segment

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

IMAGE_FORMATS = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}
MEDIA_TYPES = {"3mf": "model/3mf", "stl": "model/stl"}
STATUS = {"invalid_input": 422, "gpu_oom": 507, "internal_error": 500}  # 507: CLAUDECODE.md

ImageFile = Annotated[UploadFile, File(description="PNG, JPEG or WebP")]
GlbFile = Annotated[UploadFile, File(description="binary glTF (.glb)")]


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def parse[M: BaseModel](model: type[M], raw: str) -> M:
    try:
        return model.model_validate_json(raw)
    except ValidationError as e:
        raise HTTPException(422, e.errors(include_url=False, include_context=False)) from None


async def read_upload(f: UploadFile) -> bytes:
    limit_mb = get_settings().max_upload_mb
    data = await f.read(limit_mb * 2**20 + 1)
    if len(data) > limit_mb * 2**20:
        raise HTTPException(413, f"{f.filename or 'upload'} is over {limit_mb} MB")
    return data


async def read_image(f: UploadFile) -> tuple[bytes, Image.Image, str]:
    """The upload's bytes, the decoded image and its file extension."""
    data = await read_upload(f)
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:  # PIL raises many types for corrupt, unknown or oversized images
        img = None
    if img is None or img.format not in IMAGE_FORMATS:
        raise HTTPException(415, "image must be PNG, JPEG or WebP")
    return data, img, IMAGE_FORMATS[img.format]


async def read_glb(f: UploadFile) -> bytes:
    data = await read_upload(f)
    if len(data) < 12:
        raise HTTPException(415, "not a GLB file")
    magic, version, length = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or length != len(data):
        raise HTTPException(415, "not a GLB file (bad glTF 2.0 header)")
    return data


def save(stage: str, opts: s.Options, files: dict[str, Any]) -> str | None:
    """Write the stage's options and files (bytes, or JSON-able) to the run folder if enabled."""
    saver = OutputSaver.for_request(opts.save_outputs, opts.run_id)
    saver.save_json(f"{stage}_options.json", opts.model_dump())
    for name, value in files.items():
        if isinstance(value, bytes):
            saver.save_bytes(f"{stage}_{name}", value)
        else:
            saver.save_json(f"{stage}_{name}", value)
    return str(saver.run_dir) if saver.run_dir else None


async def run[T](stage: str, fn: Callable[[], T], *, gpu: bool = False) -> T:
    """Run a non-streaming stage in a worker thread; stage errors become HTTP errors."""
    try:
        if gpu:
            async with gpu_job(stage):  # queues while another GPU job runs
                return await anyio.to_thread.run_sync(fn)
        with timed(stage):
            return await anyio.to_thread.run_sync(fn)
    except Exception as exc:
        event = error_event(stage, exc)
        if event["code"] == "internal_error":
            log.exception("stage %s failed", stage)
        raise HTTPException(STATUS[event["code"]], event) from None


def parts_data(stage: str, opts: s.Options, glb_in: bytes, r: PartsResult) -> dict[str, Any]:
    info: dict[str, Any] = {"parts": r.parts, "meta": r.meta}
    run_dir = save(stage, opts, {"input.glb": glb_in, "parts.glb": r.glb, "parts.json": info})
    return s.PartsData(glb=b64(r.glb), run_dir=run_dir, **info).model_dump()


@router.post("/segment", response_model=s.SegmentResponse)
async def segment_endpoint(
    image: ImageFile,
    options: Annotated[str, Form(description=s.options_doc(s.SegmentOptions))] = "{}",
) -> dict[str, Any]:
    """Cut the object out of a photo. Takes the GPU lock (queues while it is busy)."""
    opts = parse(s.SegmentOptions, options)
    data, img, ext = await read_image(image)

    def fn() -> dict[str, Any]:
        prompt = SegmentPrompt(opts.text, opts.points, opts.box, opts.mask_index)
        r = segment(img, prompt, lambda pct, msg: None, hard_edge=opts.hard_edge)
        meta = {"chosen": r.chosen, "bbox": r.bbox, "scale": r.scale, **r.meta}
        run_dir = save(
            "segment",
            opts,
            {
                f"input.{ext}": data,
                "cutout.png": r.rgba_png,
                "mask.png": r.mask_png,
                "meta.json": meta,
            },
        )
        return s.SegmentResponse(
            cutout_png=b64(r.rgba_png),
            mask_png=b64(r.mask_png),
            candidates=[
                s.Candidate(preview_png=b64(c.preview_png), score=c.score) for c in r.candidates
            ],
            chosen=r.chosen,
            bbox=r.bbox,
            scale=r.scale,
            meta=r.meta,
            run_dir=run_dir,
        ).model_dump()

    return await run("segment", fn, gpu=True)


@router.post("/segment/apply-mask", response_model=s.SegmentEditResponse)
async def apply_mask_endpoint(
    image: ImageFile,
    mask: Annotated[UploadFile, File(description="PNG, photo size: white = object, black = not")],
    options: Annotated[str, Form(description=s.options_doc(s.SegmentEditOptions))] = "{}",
) -> dict[str, Any]:
    """Cutout from a hand-edited mask (brush, eraser, grow / shrink). CPU only, unless
    matte_edge: then BiRefNet mattes the edge band under the GPU lock."""
    opts = parse(s.SegmentEditOptions, options)
    data, img, ext = await read_image(image)
    _, mask_img, _ = await read_image(mask)

    def fn() -> dict[str, Any]:
        r = cutout_from_mask(
            img, mask_img, opts.hard_edge, opts.keep_largest, opts.fill_small_holes, opts.matte_edge
        )
        meta = {"bbox": r.bbox, "scale": r.scale, **r.meta}
        files = {f"input.{ext}": data, "cutout.png": r.rgba_png, "mask.png": r.mask_png}
        run_dir = save("apply_mask", opts, {**files, "meta.json": meta})
        return s.SegmentEditResponse(
            cutout_png=b64(r.rgba_png),
            mask_png=b64(r.mask_png),
            bbox=r.bbox,
            scale=r.scale,
            meta=r.meta,
            run_dir=run_dir,
        ).model_dump()

    return await run("apply_mask", fn, gpu=opts.matte_edge)


@router.post(
    "/preprocess",
    response_model=s.PreprocessData,
    responses=s.ndjson_responses(s.PreprocessResultEvent),
)
async def preprocess_endpoint(
    image: Annotated[UploadFile, File(description="RGBA cutout PNG from /api/segment")],
    options: Annotated[str, Form(description=s.options_doc(s.PreprocessOptions))] = "{}",
) -> Any:
    """Remove colour, keep shading. JSON (classical, CPU); mode shading_model is an NDJSON
    stream and takes the GPU lock. The cutout stays the input for anything colour-related."""
    opts = parse(s.PreprocessOptions, options)
    data, img, ext = await read_image(image)
    if "A" not in img.getbands() or img.getchannel("A").getextrema()[1] == 0:
        raise HTTPException(422, "the cutout needs a non-empty alpha channel")
    model = opts.mode == "shading_model"
    if model and not intrinsic.available():
        raise HTTPException(422, "the intrinsic model is not downloaded (docs/compat.md)")

    def fn(report: Report) -> dict[str, Any]:
        r = preprocess(img.convert("RGBA"), opts, report, intrinsic.shading if model else None)
        files: dict[str, Any] = {f"input.{ext}": data, "preprocessed.png": r.rgba_png}
        if r.clusters_png and r.shading_png:
            files |= {"clusters.png": r.clusters_png, "shading.png": r.shading_png}
        run_dir = save("preprocess", opts, {**files, "meta.json": r.meta})
        return s.PreprocessData(
            rgba_png=b64(r.rgba_png),
            clusters_png=b64(r.clusters_png) if r.clusters_png else None,
            shading_png=b64(r.shading_png) if r.shading_png else None,
            meta=r.meta,
            run_dir=run_dir,
        ).model_dump()

    if model:
        return ndjson_response("preprocess", fn, gpu=True)
    return await run("preprocess", lambda: fn(lambda pct, msg: None))


@router.post(
    "/generate",
    response_class=StreamingResponse,
    responses=s.ndjson_responses(s.GenerateResultEvent),
)
async def generate_endpoint(
    image: Annotated[UploadFile, File(description="RGBA cutout PNG from /api/segment")],
    options: Annotated[str, Form(description=s.options_doc(s.GenerateOptions))] = "{}",
) -> StreamingResponse:
    """Image to 3D mesh. NDJSON stream; takes the GPU lock."""
    opts = parse(s.GenerateOptions, options)
    data, img, ext = await read_image(image)

    def fn(report: Report) -> dict[str, Any]:
        r = generate(img, report, opts.resolution, opts.steps, opts.guidance, opts.seed)
        meta = r.meta | {
            "input_variant": opts.input_variant,
            "preprocess_hash": opts.preprocess_hash,
        }
        files = {f"input.{ext}": data, "mesh.glb": r.glb, "meta.json": meta}
        return s.GenerateData(
            glb=b64(r.glb), meta=meta, run_dir=save("generate", opts, files)
        ).model_dump()

    return ndjson_response("generate", fn, gpu=True)


@router.post("/postprocess", response_model=s.PostprocessResponse)
async def postprocess_endpoint(
    glb: GlbFile,
    options: Annotated[str, Form(description=s.options_doc(s.PostprocessOptions))] = "{}",
) -> dict[str, Any]:
    """Repair, orient, scale and check printability. CPU only."""
    opts = parse(s.PostprocessOptions, options)
    data = await read_glb(glb)

    def fn() -> dict[str, Any]:
        stage_opts = pp.PostprocessOptions(**opts.model_dump(exclude={"save_outputs", "run_id"}))
        r = pp.postprocess(data, stage_opts, lambda pct, msg: None)
        files = {"input.glb": data, "print.glb": r.glb, "report.json": r.report}
        run_dir = save("postprocess", opts, files)
        return s.PostprocessResponse(glb=b64(r.glb), report=r.report, run_dir=run_dir).model_dump()

    return await run("postprocess", fn)


@router.post(
    "/parts", response_class=StreamingResponse, responses=s.ndjson_responses(s.PartsResultEvent)
)
async def parts_endpoint(
    glb: GlbFile, options: Annotated[str, Form(description=s.options_doc(s.PartsOptions))] = "{}"
) -> StreamingResponse:
    """Split a mesh into printable parts (auto), or carve parts out under clicks. NDJSON
    stream; takes the GPU lock."""
    opts = parse(s.PartsOptions, options)
    data = await read_glb(glb)

    def fn(report: Report) -> dict[str, Any]:
        r = segment_parts(
            data,
            opts.mode,
            points=opts.points,
            n_parts=opts.n_parts,
            seed=opts.seed,
            report=report,
            granularity=opts.granularity,
        )
        return parts_data("parts", opts, data, r)

    return ndjson_response("parts", fn, gpu=True)


@router.post("/parts/merge", response_model=s.PartsData)
async def merge_endpoint(
    glb: GlbFile, options: Annotated[str, Form(description=s.options_doc(s.MergeOptions))]
) -> dict[str, Any]:
    """Merge parts into the first id. CPU only."""
    opts = parse(s.MergeOptions, options)
    data = await read_glb(glb)
    return await run(
        "merge", lambda: parts_data("merge", opts, data, merge_parts(data, opts.part_ids))
    )


@router.post("/parts/reassign", response_model=s.PartsData)
async def reassign_endpoint(
    glb: GlbFile, options: Annotated[str, Form(description=s.options_doc(s.ReassignOptions))]
) -> dict[str, Any]:
    """Move faces to another (or a new) part. CPU only."""
    opts = parse(s.ReassignOptions, options)
    data = await read_glb(glb)
    return await run(
        "reassign",
        lambda: parts_data("reassign", opts, data, reassign(data, opts.face_ids, opts.part_id)),
    )


@router.post(
    "/export",
    response_class=Response,
    responses={
        200: {
            "description": "The print file as a download. Headers: X-Export-Warnings (JSON list), "
            "X-Run-Dir (with save_outputs).",
            "content": {"model/3mf": {}, "model/stl": {}},
        }
    },
)
async def export_endpoint(
    glb: Annotated[UploadFile, File(description="parts GLB from /api/parts")],
    options: Annotated[str, Form(description=s.options_doc(s.ExportOptions))] = "{}",
) -> Response:
    """Parts GLB to Bambu 3MF (per-part filaments), plain 3MF or STL. CPU only."""
    opts = parse(s.ExportOptions, options)
    data = await read_glb(glb)

    def fn() -> Response:
        r = export(data, opts.colors, opts.filament_map, opts.fmt)
        name = f"model.{r.filename_ext}"
        meta = r.meta | {"warnings": r.warnings}
        run_dir = save("export", opts, {"input.glb": data, name: r.data, "meta.json": meta})
        headers = {
            "Content-Disposition": f'attachment; filename="{name}"',
            "X-Export-Warnings": json.dumps(r.warnings),
        }
        if run_dir:
            headers["X-Run-Dir"] = run_dir
        return Response(r.data, media_type=MEDIA_TYPES[r.filename_ext], headers=headers)

    return await run("export", fn)
