"""Multi-view check: does the generated mesh's silhouette from each view match that view's mask?

CPU only. The mesh is the generate stage's GLB (+Y up, centred); each view's camera yaw is
VIEW_YAW (docs/compat.md, Hunyuan3D-2mv, for the convention).
"""

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh
from numpy.typing import NDArray
from PIL import Image

from img2print.adapters.hunyuan3d_2mv import VIEW_YAW, ViewName
from img2print.config import get_settings
from img2print.mesh.render import silhouette
from img2print.mesh.repair import decimate

WORK = 256  # masks are compared at this size (longest side of the mask's bbox ~ 80 % of it)
RENDER_FACES = 60_000  # the silhouette needs no detail; PIL draws one polygon per face
SCALES = np.linspace(0.85, 1.15, 7)
SHIFTS = range(-8, 9, 2)
SWAP_HINT_GAIN = 0.05
SWAPPED: dict[ViewName, ViewName] = {"left": "right", "right": "left"}

Mask = NDArray[np.bool_]


@dataclass
class ConsistencyResult:
    views: dict[str, dict[str, Any]]  # view -> iou, verdict, overlay_png, swapped_iou
    verdict: str  # the worst view's
    hint: str | None


def check(glb: bytes, masks: dict[ViewName, Image.Image]) -> ConsistencyResult:
    mesh = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")
    v, f = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    if len(f) > RENDER_FACES:
        v, f = decimate(v, f, RENDER_FACES)
    renders: dict[float, Mask] = {}

    def render(view: ViewName) -> Mask:
        yaw = VIEW_YAW[view]
        if yaw not in renders:
            renders[yaw] = silhouette(v, f, yaw, 2 * WORK)
        return renders[yaw]

    s = get_settings()
    views: dict[str, dict[str, Any]] = {}
    for view, img in masks.items():
        m = _work_mask(img)
        iou, overlay = align(render(view), m)
        views[view] = {"iou": round(iou, 3), "verdict": verdict(iou, s), "overlay_png": overlay}
        if view in SWAPPED:
            views[view]["swapped_iou"] = round(align(render(SWAPPED[view]), m)[0], 3)

    sides = [views[k] for k in SWAPPED if k in views]
    hint = None
    if sides and np.mean([x["swapped_iou"] - x["iou"] for x in sides]) > SWAP_HINT_GAIN:
        hint = "side view labels may be swapped"
    order = ["bad", "check", "ok"]
    worst = min((x["verdict"] for x in views.values()), key=order.index, default="ok")
    return ConsistencyResult(views, worst, hint)


def verdict(iou: float, s: Any) -> str:
    return "ok" if iou >= s.consistency_ok else "check" if iou >= s.consistency_check else "bad"


def _work_mask(img: Image.Image) -> Mask:
    """The view's mask (alpha of a cutout, or an L mask), cropped to its bbox and padded into a
    WORK x WORK square."""
    a = np.asarray(img.getchannel("A") if "A" in img.getbands() else img.convert("L")) > 127
    if not a.any():
        raise ValueError("a view mask is empty")
    ys, xs = np.nonzero(a)
    crop = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return _place(crop, 0.8 * WORK / max(crop.shape), 0, 0)


def _place(crop: Mask, scale: float, dx: int, dy: int) -> Mask:
    """crop resized by scale and centred in a WORK x WORK canvas, shifted by (dx, dy)."""
    h, w = (max(1, round(n * scale)) for n in crop.shape)
    small = np.asarray(Image.fromarray(crop).resize((w, h), Image.Resampling.NEAREST), bool)
    out = np.zeros((WORK, WORK), bool)
    y0, x0 = (WORK - h) // 2 + dy, (WORK - w) // 2 + dx
    ys, xs = slice(max(y0, 0), min(y0 + h, WORK)), slice(max(x0, 0), min(x0 + w, WORK))
    out[ys, xs] = small[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0]
    return out


def align(render: Mask, mask: Mask) -> tuple[float, bytes]:
    """Fit the render to the mask: bbox heights give the scale, bbox centres the shift; then a
    small search over scale and shift for the best IoU. Returns the IoU and an overlay PNG
    (mask only: blue, render only: orange, both: grey)."""
    ys, xs = np.nonzero(render)
    crop = render[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mys, mxs = np.nonzero(mask)
    base = (mys.max() - mys.min() + 1) / crop.shape[0]
    cy, cx = (mys.min() + mys.max()) / 2 - WORK / 2, (mxs.min() + mxs.max()) / 2 - WORK / 2
    best, best_r = -1.0, mask
    for k in SCALES:
        for dy in SHIFTS:
            for dx in SHIFTS:
                r = _place(crop, base * k, round(cx) + dx, round(cy) + dy)
                iou = float((r & mask).sum() / max((r | mask).sum(), 1))
                if iou > best:
                    best, best_r = iou, r
    rgb = np.full((WORK, WORK, 3), 255, np.uint8)
    rgb[mask & ~best_r] = (60, 120, 230)
    rgb[best_r & ~mask] = (240, 140, 30)
    rgb[mask & best_r] = (150, 150, 150)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    return best, buf.getvalue()
