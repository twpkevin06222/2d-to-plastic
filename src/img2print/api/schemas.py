"""Request options, responses and the NDJSON event schema of the stage endpoints.

Binary payloads (PNG, GLB) travel as base64 strings in JSON.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from img2print.adapters.hunyuan3d_2mv import ViewName
from img2print.core.outputs import RUN_ID_PATTERN
from img2print.core.progress import NDJSON
from img2print.stages import preprocess as pre

# Schemas referenced from hand-written OpenAPI content (the NDJSON events and the `options`
# form fields); app.py merges them into the document's components.
OPENAPI_DEFS: dict[str, Any] = {}
REF = "#/components/schemas/{model}"


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    save_outputs: bool = Field(False, description="save inputs, outputs and options to disk")
    run_id: str | None = Field(
        None,
        pattern=RUN_ID_PATTERN,
        description="output folder name; reuse it across stages to save into one folder",
    )


class ViewOptions(Options):
    view: ViewName | None = Field(
        None, description="multi-view: which view this image is; saves under views/<view>/"
    )


InputVariant = Literal["cutout", "shading_classical", "shading_model"]


class SegmentOptions(ViewOptions):
    """text, points and/or box; none of them means auto (largest salient object)."""

    text: str | None = None
    points: list[tuple[float, float, Annotated[int, Field(ge=0, le=1)]]] | None = Field(
        None, description="[x, y, label] in image pixels; label 1 = object, 0 = background"
    )
    box: tuple[float, float, float, float] | None = Field(None, description="[x0, y0, x1, y1]")
    mask_index: int | None = Field(None, ge=0, description="pick this candidate, not the best")
    hard_edge: bool = Field(
        False, description="fully opaque or transparent cutout: fewer flaky sheets on fur and hair"
    )


class SegmentEditOptions(ViewOptions):
    hard_edge: bool = Field(
        False, description="fully opaque or transparent cutout: fewer flaky sheets on fur and hair"
    )
    keep_largest: bool = Field(False, description="keep only the largest connected piece")
    fill_small_holes: bool = Field(False, description="fill holes under 1 % of the mask area")
    matte_edge: bool = Field(
        False, description="refine a band around the edge with BiRefNet matting (GPU lock)"
    )


class PreprocessOptions(ViewOptions, pre.PreprocessOptions):
    pass


class GenerateOptions(Options):
    generator: Literal["auto", "direct3d_s2", "hunyuan3d_2mv"] = Field(
        "auto", description="auto: one view -> direct3d_s2, two or more -> hunyuan3d_2mv"
    )
    resolution: Literal[512, 1024] = Field(512, description="direct3d_s2 only")
    octree_resolution: Literal[256, 380, 512] = Field(380, description="hunyuan3d_2mv only")
    num_chunks: int = Field(20000, ge=1000, le=200000, description="hunyuan3d_2mv only")
    steps: int = Field(50, ge=1, le=200)
    guidance: float | None = Field(
        None, ge=0, description="None: the model's default (direct3d_s2 7.0, hunyuan3d_2mv 5.0)"
    )
    seed: int | None = None
    input_variant: InputVariant | dict[ViewName, InputVariant] = Field(
        "cutout",
        description="what each view image is (one value for all views, or per view), recorded "
        "in the meta to compare runs",
    )
    preprocess_hash: str | None = Field(
        None, max_length=64, description="meta.options_hash of /api/preprocess, if used"
    )


class PostprocessOptions(Options):
    target_height_mm: float | None = Field(None, gt=0)
    target_longest_mm: float | None = Field(None, gt=0)
    target_faces: int | None = Field(None, gt=0)
    min_component_ratio: float = Field(0.01, ge=0, le=1)
    fill_holes: bool = True
    base_cut_mm: float = Field(0.0, ge=0)
    up_axis: Literal["+x", "-x", "+y", "-y"] = "+y"
    nozzle_mm: float = Field(0.4, ge=0)
    hollow: bool = False
    wall_mm: float = Field(2.0, gt=0)
    smooth_iterations: int = Field(0, ge=0)


class PartsOptions(Options):
    mode: Literal["auto", "click"] = "auto"
    points: list[tuple[float, float, float]] | None = Field(
        None, description="click mode: [x, y, z] in GLB metres"
    )
    n_parts: int | None = Field(None, ge=2, description="auto mode: PartField into this many")
    seed: int | None = 42
    granularity: Literal["small", "medium", "large"] | None = None


class MergeOptions(Options):
    part_ids: list[int] = Field(min_length=2, description="merged into the first id")


class ReassignOptions(Options):
    face_ids: list[int] = Field(min_length=1, description="GLB face indices in node order")
    part_id: int = Field(ge=0, description="an existing part, or the next free id for a new one")


class ExportOptions(Options):
    colors: dict[int, str] = Field(default_factory=dict, description="part id -> #RRGGBB")
    filament_map: dict[int, int] | None = Field(None, description="part id -> filament slot")
    fmt: Literal["bambu_3mf", "3mf", "stl"] = "bambu_3mf"


class Candidate(BaseModel):
    preview_png: str
    score: float


class SegmentResponse(BaseModel):
    cutout_png: str = Field(description="base64 RGBA PNG, the input of /api/generate")
    mask_png: str
    candidates: list[Candidate]
    chosen: int
    bbox: tuple[int, int, int, int]
    scale: float
    meta: dict[str, Any]
    run_dir: str | None = None


class SegmentEditResponse(BaseModel):
    cutout_png: str = Field(description="base64 RGBA PNG, the input of /api/generate")
    mask_png: str
    bbox: tuple[int, int, int, int]
    scale: float
    meta: dict[str, Any]
    run_dir: str | None = None


class PreprocessData(BaseModel):
    rgba_png: str = Field(description="base64 RGBA PNG, same size and alpha as the cutout")
    clusters_png: str | None = Field(None, description="debug: albedo cluster per pixel")
    shading_png: str | None = Field(None, description="debug: shading map")
    meta: dict[str, Any]
    run_dir: str | None = None


class ConsistencyView(BaseModel):
    iou: float
    verdict: Literal["ok", "check", "bad"]
    overlay_png: str = Field(description="base64 PNG: mask only blue, mesh only orange, both grey")
    swapped_iou: float | None = Field(None, description="side views: IoU with left/right swapped")


class ConsistencyReport(BaseModel):
    views: dict[ViewName, ConsistencyView]
    verdict: Literal["ok", "check", "bad"] = Field(description="the worst view's")
    hint: str | None = None


class GenerateData(BaseModel):
    glb: str = Field(description="base64 GLB: metres, +Y up, centred, height 1, front at +Z")
    meta: dict[str, Any]
    consistency: ConsistencyReport | None = Field(None, description="multi-view runs only")
    run_dir: str | None = None


class PostprocessResponse(BaseModel):
    glb: str = Field(description="base64 GLB: metres, +Y up, real size")
    report: dict[str, Any] = Field(description="printability report")
    run_dir: str | None = None


class PartsData(BaseModel):
    glb: str = Field(description="base64 parts GLB: nodes part_000, part_001, ...")
    parts: list[dict[str, Any]]
    meta: dict[str, Any]
    run_dir: str | None = None


class ProgressEvent(BaseModel):
    type: Literal["progress"]
    stage: str
    pct: float = Field(description="0..1")
    msg: str = Field(description='"waiting for GPU" while queued for the GPU lock')


class ErrorEvent(BaseModel):
    type: Literal["error"]
    stage: str
    code: Literal["invalid_input", "gpu_oom", "internal_error"]
    message: str
    vram: dict[str, Any] | None = Field(None, description="with gpu_oom")


class GenerateResultEvent(BaseModel):
    type: Literal["result"]
    stage: Literal["generate"]
    data: GenerateData


class PreprocessResultEvent(BaseModel):
    type: Literal["result"]
    stage: Literal["preprocess"]
    data: PreprocessData


class PartsResultEvent(BaseModel):
    type: Literal["result"]
    stage: Literal["parts"]
    data: PartsData


def ndjson_responses(result: type[BaseModel]) -> dict[int | str, dict[str, Any]]:
    """OpenAPI `responses` for an NDJSON stream whose final event is `result`."""
    event = Annotated[ProgressEvent | result | ErrorEvent, Field(discriminator="type")]  # type: ignore[valid-type]
    schema = TypeAdapter(event).json_schema(ref_template=REF)
    OPENAPI_DEFS.update(schema.pop("$defs", {}))
    return {
        200: {
            "description": "NDJSON stream, one event per line: zero or more `progress` events, "
            "then exactly one `result` or `error` event. Input errors found before the stream "
            "starts are HTTP 4xx instead.",
            "content": {NDJSON: {"schema": schema}},
        }
    }


def options_doc(model: type[BaseModel]) -> str:
    """Description of an `options` form field, and register its schema for the docs."""
    OPENAPI_DEFS[model.__name__] = model.model_json_schema(ref_template=REF)
    return f"JSON object, schema {model.__name__}"
