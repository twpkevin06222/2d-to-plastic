"""Stage 3: geometry generation -> untextured, decimated, normalised GLB.

One view goes to Direct3D-S2, several to Hunyuan3D-2mv (generator "auto"). Runs on the GPU:
the caller holds the GPU lock (core.progress.ndjson_response(gpu=True), or core.gpu.gpu_job), as
for every stage; this function stays sync and lock-free.
"""

import gc
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import torch
import trimesh
from PIL import Image

from img2print.adapters import direct3d_s2, hunyuan3d_2mv
from img2print.adapters.hunyuan3d_2mv import VIEWS, ViewName
from img2print.config import get_settings
from img2print.mesh.repair import decimate

GeneratorName = Literal["auto", "direct3d_s2", "hunyuan3d_2mv"]
# A view whose mask fills its bounding box this much more or less than the others' median, or
# a front/back (left/right) pair whose outlines differ this much in aspect, suggests a bad mask.
FILL_TOLERANCE = 0.25
PAIR_ASPECT_TOLERANCE = 1.3


@dataclass
class GenerateResult:
    glb: bytes  # one node, metres, +Y up, centred, height 1
    meta: dict[str, Any]


def pick_generator(generator: GeneratorName, views: list[str]) -> str:
    """auto: one view -> Direct3D-S2, more -> Hunyuan3D-2mv. Raises ValueError for
    direct3d_s2 with several views."""
    if generator == "auto":
        return "direct3d_s2" if len(views) == 1 else "hunyuan3d_2mv"
    if generator == "direct3d_s2" and len(views) > 1:
        raise ValueError(
            f"Direct3D-S2 takes one image, got {len(views)} views ({', '.join(views)}): "
            "send the front view only, or use generator auto or hunyuan3d_2mv"
        )
    return generator


def generate(
    views: Image.Image | dict[ViewName, Image.Image],
    report: Callable[[float, str], None],
    resolution: Literal[512, 1024] = 512,
    steps: int = 50,
    guidance: float | None = None,
    seed: int | None = None,
    generator: GeneratorName = "auto",
    octree_resolution: int = 380,
    num_chunks: int = 20000,
) -> GenerateResult:
    """views: RGBA cutouts by view name, "front" required; a bare image is the front view.
    guidance None = the model's default (Direct3D-S2 7.0, Hunyuan3D-2mv 5.0). Each model
    recentres its input itself, so the cutouts go in unchanged, all views alike."""
    if isinstance(views, Image.Image):
        views = {"front": views}
    if "front" not in views:
        raise ValueError("the front view is required")
    views = {k: views[k] for k in VIEWS if k in views}  # canonical order
    for name, img in views.items():
        if img.mode != "RGBA":
            raise ValueError(f"{name} view must be RGBA (a segment cutout), got {img.mode}")
        if img.getchannel("A").getextrema()[1] == 0:
            raise ValueError(f"{name} view alpha is empty: nothing to generate")
    if resolution not in (512, 1024):
        raise ValueError(f"resolution must be 512 or 1024, got {resolution}")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    model = pick_generator(generator, list(views))
    seed = secrets.randbelow(2**31) if seed is None else seed

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.init()  # type: ignore[no-untyped-call]  # resetting stats before CUDA is initialised raises
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sub = lambda p, m: report(0.85 * p, m)  # noqa: E731
    # The two generators never share the GPU: unload the other one before this one loads.
    (hunyuan3d_2mv if model == "direct3d_s2" else direct3d_s2).unload()
    oom = None
    try:
        if model == "direct3d_s2":
            g = 7.0 if guidance is None else guidance
            raw = direct3d_s2.generate(views["front"], resolution, steps, g, seed, sub)
        else:
            raw = hunyuan3d_2mv.generate_multiview(
                views, steps, octree_resolution, guidance, num_chunks, seed, sub
            )
    except torch.OutOfMemoryError as exc:
        oom = str(exc).splitlines()[0]
    if oom is not None:  # outside the except block, so the traceback's tensors can be freed
        gc.collect()
        torch.cuda.empty_cache()
        if model == "direct3d_s2":
            at = f"resolution {resolution}"
            hint = " Retry at resolution 512." if resolution == 1024 else ""
        else:
            at = f"octree resolution {octree_resolution}"
            hint = " Retry at a lower octree resolution or fewer chunks."
        raise torch.OutOfMemoryError(f"{model} ran out of GPU memory at {at}.{hint} ({oom})")
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**3 if cuda else 0.0

    report(0.85, f"decimating {len(raw.faces):,} faces")
    glb, faces, transform = finish(raw, get_settings().generate_max_faces)
    report(1.0, "done")
    meta: dict[str, Any] = {
        "generator": model,
        "views_used": list(views),
        "view_warnings": view_warnings(views),
        "seed": seed,
        "steps": steps,
        "raw_faces": len(raw.faces),
        "faces": faces,
        "vram_peak_gb": round(peak, 2),
        "seconds": round(seconds, 1),
        "transform": transform,
    }
    if model == "direct3d_s2":
        meta["resolution"] = resolution
    else:
        meta["octree_resolution"] = octree_resolution
    return GenerateResult(glb, meta)


def view_warnings(views: dict[ViewName, Image.Image]) -> list[str]:
    """Warnings (not errors) for views whose outlines disagree in a way a bad mask would."""
    stats = {}
    for name, img in views.items():
        a = np.asarray(img.getchannel("A")) > 127
        ys, xs = np.nonzero(a)
        if len(ys) == 0:
            continue
        h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
        stats[name] = (h / w, a.sum() / (h * w))
    out = []
    if len(stats) > 1:
        median = float(np.median([f for _, f in stats.values()]))
        for name, (_, fill) in stats.items():
            if abs(fill - median) > FILL_TOLERANCE:
                out.append(
                    f"{name}: the object fills {fill:.0%} of its bounding box, the other views "
                    f"about {median:.0%}; check its mask"
                )
    for one, other in (("front", "back"), ("left", "right")):
        if one in stats and other in stats:
            ra, rb = stats[one][0], stats[other][0]
            if max(ra, rb) / min(ra, rb) > PAIR_ASPECT_TOLERANCE:
                out.append(
                    f"{one} and {other} outlines differ in shape (height / width {ra:.2f} vs "
                    f"{rb:.2f}); they should mirror each other: check the masks and the pose"
                )
    return out


def finish(mesh: trimesh.Trimesh, max_faces: int) -> tuple[bytes, int, dict[str, Any]]:
    """Geometry only, decimated to max_faces, centred, height 1; GLB bytes + the transform."""
    v, f = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    if len(f) > max_faces:
        v, f = decimate(v, f, max_faces)
    lo, hi = v.min(0), v.max(0)
    centre = (lo + hi) / 2
    scale = 1.0 / float(hi[1] - lo[1])  # both adapters return +Y up; height along Y
    out = trimesh.Trimesh((v - centre) * scale, f, process=False)  # drops any colour/texture
    transform = {"translate": (-centre).tolist(), "scale": scale, "note": "v' = (v + t) * s"}
    return cast(bytes, out.export(file_type="glb")), len(f), transform
