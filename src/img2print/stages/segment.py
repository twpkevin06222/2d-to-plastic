"""Stage 1: SAM 3 + matting -> RGBA cutout framed for Direct3D-S2.

Direct3D-S2 (docs/compat.md) crops its RGBA input at alpha > 0, composites onto white, pads to a
centred square, resizes to 518 and pads 16 px. So the cutout must have exactly zero alpha off the
object; we hand it the same framing (square, centred, 16/518 margin, 518 px, white under alpha 0).
"""

import io
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps
from scipy import ndimage

from img2print.adapters import matting, sam3

OUT_SIZE = 518  # Direct3D-S2 / DINOv2 input size
MARGIN = 16 / 518  # per side, as Direct3D-S2's own extra_pad
MIN_ALPHA = 0.1  # faint matte noise widens Direct3D-S2's crop and grows a ground plate
BAND_FRAC = 0.05  # matting band half-width, fraction of the bbox's longest side
HOLE_FRAC = 0.01  # holes smaller than this fraction of the mask area are filled
PREVIEW_PX = 256

Point = tuple[float, float, int]  # x, y, label (1 positive, 0 negative), oriented-image pixels
Box = tuple[float, float, float, float]  # x0, y0, x1, y1


@dataclass
class SegmentPrompt:
    """text, clicks and/or box; nothing means auto (largest salient object)."""

    text: str | None = None
    points: list[Point] | None = None
    box: Box | None = None
    mask_index: int | None = None  # pick this candidate instead of the best one

    def __post_init__(self) -> None:
        if self.text is not None and (self.points or self.box):
            raise ValueError("text cannot be combined with points or box")
        if self.text is not None and not self.text.strip():
            raise ValueError("text prompt is empty")


@dataclass
class Candidate:
    preview_png: bytes  # binary mask, longest side PREVIEW_PX
    score: float


@dataclass
class SegmentResult:
    rgba_png: bytes  # OUT_SIZE x OUT_SIZE cutout
    mask_png: bytes  # cleaned binary mask, original (EXIF-oriented) image size
    candidates: list[Candidate]
    chosen: int  # index into candidates
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive) of the alpha in the photo
    scale: float  # output px per photo px
    meta: dict[str, float | int] = field(default_factory=dict)


@dataclass
class CutoutResult:
    rgba_png: bytes
    mask_png: bytes
    bbox: tuple[int, int, int, int]
    scale: float
    meta: dict[str, float | int]


def segment(
    image: Image.Image,
    prompt: SegmentPrompt,
    report: Callable[[float, str], None],
    hard_edge: bool = False,
) -> SegmentResult:
    image = ImageOps.exif_transpose(image).convert("RGB")
    report(0.05, "segmenting")
    if prompt.text is not None:
        cands = sam3.predict(image, text=prompt.text)
        if not cands:
            raise ValueError(f"SAM 3 found no {prompt.text!r} in the image")
    elif prompt.points or prompt.box:
        cands = sam3.predict(image, points=prompt.points, box=prompt.box)
    else:
        report(0.05, "finding the salient object")
        salient = largest_component(matting.refine(image, np.ones(image.size[::-1], bool)) > 0.5)
        if not salient.any():
            raise ValueError("no salient object found; give a text, click or box prompt")
        cands = sam3.predict(image, box=bbox(salient))
    chosen = pick(cands, prompt.points, prompt.mask_index)

    report(0.4, "matting")
    matte = matting.refine(image, largest_component(cands[chosen].mask))
    report(0.8, "cleaning mask")
    mask = clean_mask(cands[chosen].mask, matte)
    alpha = band_alpha(mask, matte)
    report(0.9, "framing")
    rgba, box, scale = frame(image, alpha)
    if hard_edge:
        rgba = harden(rgba)
    report(1.0, "done")
    return SegmentResult(
        rgba_png=_png(rgba),
        mask_png=_png(_mask_img(mask)),
        candidates=[Candidate(_png(_preview(c.mask)), round(c.score, 4)) for c in cands],
        chosen=chosen,
        bbox=box,
        scale=scale,
        meta={"width": image.width, "height": image.height, "out_size": OUT_SIZE},
    )


def cutout_from_mask(
    image: Image.Image,
    mask: Image.Image,
    hard_edge: bool = False,
    keep_largest: bool = False,
    fill_small_holes: bool = False,
    matte_edge: bool = False,
) -> CutoutResult:
    """Cutout from a mask edited by hand (white = object), through the same post-mask steps as
    segment(), each optional. By default the mask is final: matting would pull a hand-drawn
    edge back to where it thinks the object is. matte_edge mattes only a band around the edge
    (band_alpha) and needs the GPU (BiRefNet): the caller holds the GPU lock."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    if mask.size != image.size:
        raise ValueError(
            f"mask is {mask.width}x{mask.height}, the photo {image.width}x{image.height}"
        )
    m = np.asarray(mask.convert("L")) >= 128
    if not m.any():
        raise ValueError("the mask is empty")
    if keep_largest:
        m = largest_component(m)
    matte = matting.refine(image, m) if matte_edge else None
    if fill_small_holes:
        m = fill_holes(m, matte)
    alpha = band_alpha(m, matte) if matte is not None else m.astype(np.float32)
    rgba, box, scale = frame(image, alpha)
    if hard_edge:
        rgba = harden(rgba)
    return CutoutResult(
        rgba_png=_png(rgba),
        mask_png=_png(_mask_img(m)),
        bbox=box,
        scale=scale,
        meta={"width": image.width, "height": image.height, "out_size": OUT_SIZE},
    )


def pick(cands: list[sam3.Mask], points: list[Point] | None, index: int | None) -> int:
    """index if given, else the highest score among masks containing every positive click."""
    if index is not None:
        if not 0 <= index < len(cands):
            raise ValueError(f"mask_index {index} out of range (0..{len(cands) - 1})")
        return index
    pos = [(int(x), int(y)) for x, y, label in points or [] if label == 1]
    order = sorted(range(len(cands)), key=lambda i: -cands[i].score)
    hits = [i for i in order if all(_inside(cands[i].mask, x, y) for x, y in pos)]
    return (hits or order)[0]


def largest_component(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    labels, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask, bool)
    sizes = np.bincount(labels.ravel())[1:]
    return np.asarray(labels == int(sizes.argmax()) + 1)


def clean_mask(mask: NDArray[np.bool_], matte: NDArray[np.float32]) -> NDArray[np.bool_]:
    """Largest connected component, with its holes filled if small or if the matte says object.

    SAM 3 often leaves a hole where the matte is sure (a mug's coffee surface); real holes
    (a mug handle) have a matte near 0.
    """
    return fill_holes(largest_component(mask), matte)


def fill_holes(m: NDArray[np.bool_], matte: NDArray[np.float32] | None = None) -> NDArray[np.bool_]:
    """Fill holes smaller than HOLE_FRAC of the mask, and those the matte calls object."""
    holes, n = ndimage.label(ndimage.binary_fill_holes(m) & ~m)
    if not n:
        return m
    idx = np.arange(1, n + 1)
    fill = ndimage.sum_labels(np.ones_like(holes), holes, idx) < HOLE_FRAC * m.sum()
    if matte is not None:
        fill |= ndimage.mean(matte, holes, idx) > 0.5
    return m | np.isin(holes, idx[fill])


def band_alpha(mask: NDArray[np.bool_], matte: NDArray[np.float32]) -> NDArray[np.float32]:
    """1 well inside the mask, 0 well outside, the matte in a band around its edge."""
    if not mask.any():
        raise ValueError("empty mask")
    x0, y0, x1, y1 = bbox(mask)
    width = max(3.0, BAND_FRAC * max(x1 - x0, y1 - y0))
    alpha = np.where(ndimage.distance_transform_edt(mask) > width, 1.0, matte)
    alpha = np.where(ndimage.distance_transform_edt(~mask) > width, 0.0, alpha)
    alpha[alpha < MIN_ALPHA] = 0
    return alpha.astype(np.float32)


def frame(
    image: Image.Image, alpha: NDArray[np.float32], size: int = OUT_SIZE, margin: float = MARGIN
) -> tuple[Image.Image, tuple[int, int, int, int], float]:
    """Crop to the alpha bbox, centre on a square with `margin` per side, resize to `size`."""
    x0, y0, x1, y1 = bbox(alpha > 0)
    w, h = x1 - x0, y1 - y0
    side = int(np.ceil(max(w, h) / (1 - 2 * margin)))
    rgba = np.dstack([np.asarray(image), (alpha * 255).round().astype(np.uint8)])
    canvas = np.zeros((side, side, 4), np.uint8)
    ox, oy = (side - w) // 2, (side - h) // 2
    canvas[oy : oy + h, ox : ox + w] = rgba[y0:y1, x0:x1]
    # Pillow resamples RGBA premultiplied (no fringe), which leaves black under alpha 0.
    out = np.array(Image.fromarray(canvas, "RGBA").resize((size, size), Image.Resampling.BILINEAR))
    out[out[..., 3] == 0, :3] = 255  # white under transparent, as Direct3D-S2 composites
    return Image.fromarray(out, "RGBA"), (x0, y0, x1, y1), size / side


def harden(rgba: Image.Image) -> Image.Image:
    """Alpha to 0 or 255, without 1-2 px strands and specks; small pinholes filled.

    A soft fur or hair fringe makes Direct3D-S2 grow thin flaky sheets: on a dog photo this
    cut loose pieces from 68-86 to 3-5 (docs/compat.md). Runs at the output size, after the
    resize that would soften the edge again.
    """
    a = np.array(rgba)
    solid = a[..., 3] >= 128
    m = largest_component(ndimage.binary_opening(solid, np.ones((3, 3), bool)))
    if not m.any():  # thinner than 3 px everywhere: keep the plain threshold
        m = largest_component(solid)
    m = fill_holes(m)
    a[..., 3] = np.where(m, 255, 0)
    a[~m, :3] = 255  # white under transparent, as frame() leaves it
    return Image.fromarray(a, "RGBA")


def bbox(mask: NDArray[np.bool_]) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _inside(mask: NDArray[np.bool_], x: int, y: int) -> bool:
    return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x])


def _mask_img(mask: NDArray[np.bool_]) -> Image.Image:
    return Image.fromarray(mask.astype(np.uint8) * 255, "L")


def _preview(mask: NDArray[np.bool_]) -> Image.Image:
    img = _mask_img(mask)
    img.thumbnail((PREVIEW_PX, PREVIEW_PX))
    return img


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
