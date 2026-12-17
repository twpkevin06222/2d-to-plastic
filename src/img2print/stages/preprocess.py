"""Optional stage between segment and generate: "remove colour, keep shading".

Direct3D-S2 turns colour boundaries (a white blaze next to brown fur) into ridges and folds.
This stage hands it a neutral grey image with the photo's own light and shadow but no surface
colour markings. The original cutout stays the source of truth for anything colour-related.

Classical mode (CPU), inside the alpha mask:
1. cluster surface colours on chromaticity (r, g and Lab a*, b*), which survives a coloured
   light cast; k from the silhouette score, or given;
2. soft memberships (softmax over distances, blurred a little against halos at boundaries);
3. albedo = sum of memberships x each cluster's lit brightness (70th percentile of luminance);
   shading = luminance / albedo. Luminance is linear, not L*: L* has an offset, so an L* ratio
   still depends on the albedo and leaves a step at every colour boundary;
4. small, very dark blobs (eyes, nose) are kept dark; larger dark areas count as albedo;
5. masked bilateral smoothing; tint x shading, same size, framing and alpha as the input.

Known limits: markings with little colour difference (grey vs white, black vs white) or whose
colour matches the light cast do not separate and stay as shading. Cast shadows are kept on
purpose: they are shading.
"""

import hashlib
import io
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage

Mode = Literal["none", "shading_classical", "shading_model"]
F32 = NDArray[np.float32]
U8 = Annotated[int, Field(ge=0, le=255)]
REF_PCT = 70  # a cluster's "lit albedo": this percentile of its luminance
SHADING_MAX = 1.5
DARK_PCT, DARK_ABS = 10, 0.03  # dark features: luminance below both (linear, 0..1)
FIT_SAMPLES, SIL_SAMPLES = 20_000, 2_000
SOFTNESS = 0.25  # membership softmax width, as a fraction of the closest centre distance
WORK_PX = 512  # clustering runs at most at this size; memberships are upsampled
MEDIAN_PX = 7  # colour denoising before clustering, at WORK_PX: fur strands, sensor noise
FEATURE_CONTRAST = 3.0  # a dark feature is this much darker than the ring around it
BOUNDARY_GAP_PX, BOUNDARY_PX = 6, 8  # albedo ratios: read 6-14 px off a boundary, at 1024 px
SIL_TOLERANCE = 0.05  # auto k: the fewest clusters scoring within this of the best
MIN_BOUNDARY_PX = 20
PRIOR = 0.1  # weight of each cluster's own percentile against the boundary ratios
PALETTE = np.array(
    [[230, 25, 75], [60, 180, 75], [0, 130, 200], [245, 130, 48], [145, 30, 180]], np.uint8
)


class PreprocessOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Mode = "none"
    tint_rgb: tuple[U8, U8, U8] = Field((204, 199, 191), description="grey the shading tints")
    smoothing: float = Field(0.5, ge=0, le=1, description="edge-preserving smoothing; 0 = off")
    keep_dark_features: bool = Field(True, description="keep eyes, nose: small dark blobs")
    dark_feature_max_area_frac: float = Field(
        0.01, gt=0, le=1, description="dark blobs larger than this fraction of the mask: albedo"
    )
    shading_gain: float = Field(1.0, gt=0, le=4)
    shading_gamma: float = Field(1.0, gt=0, le=4)
    n_albedo_clusters: Annotated[int, Field(ge=1, le=5)] | Literal["auto"] = Field(
        "auto", description="surface colours to normalise; auto picks 2-5 by silhouette score"
    )


def options_hash(opts: PreprocessOptions) -> str:
    """Of the stage options alone (not save_outputs / run_id), to compare runs."""
    stage = opts.model_dump(mode="json", include=set(PreprocessOptions.model_fields))
    return hashlib.sha256(repr(sorted(stage.items())).encode()).hexdigest()[:12]


@dataclass
class PreprocessResult:
    rgba_png: bytes
    clusters_png: bytes | None  # debug: albedo cluster per pixel, PALETTE colours
    shading_png: bytes | None  # debug: shading / SHADING_MAX as grey
    meta: dict[str, Any] = field(default_factory=dict)


Report = Callable[[float, str], None]
ShadingFn = Callable[[Image.Image], F32]  # model mode: RGBA cutout -> shading (H, W)


def preprocess(
    cutout: Image.Image,
    opts: PreprocessOptions,
    report: Report,
    model_shading: ShadingFn | None = None,
) -> PreprocessResult:
    """mode "none" returns the cutout as is. "shading_model" needs model_shading (the
    intrinsic adapter); the caller holds the GPU lock for it."""
    if cutout.mode != "RGBA" or cutout.getchannel("A").getextrema()[1] == 0:
        raise ValueError("the cutout needs a non-empty alpha channel")
    meta: dict[str, Any] = {"mode": opts.mode, "options_hash": options_hash(opts)}
    if opts.mode == "none":
        return PreprocessResult(_png(cutout), None, None, meta)

    timings: dict[str, float] = {}
    t = time.perf_counter()

    def lap(name: str, pct: float, msg: str) -> None:
        nonlocal t
        timings[name] = round(time.perf_counter() - t, 3)
        t = time.perf_counter()
        report(pct, msg)

    a = np.asarray(cutout, np.float32) / 255
    rgb, alpha = a[..., :3], a[..., 3]
    inside = alpha > 0.5
    if not inside.any():
        raise ValueError("the cutout has no pixel with alpha > 0.5")
    lum = _luminance(_linear(rgb))
    px_scale = max(alpha.shape) / 1024  # sigmas below are given at 1024 px
    report(0.05, "finding dark features")
    feats, n_feats = _dark_features(lum, inside, opts.dark_feature_max_area_frac)
    model = opts.mode == "shading_model"
    lap("dark_features", 0.1, "intrinsic model" if model else "clustering surface colours")

    if model:
        if model_shading is None:
            raise ValueError("shading_model mode needs the intrinsic model")
        shading = np.asarray(model_shading(cutout), np.float32)
        labels = np.zeros(lum.shape, np.int64)
        clusters: list[dict[str, Any]] = []
        lap("model", 0.6, "estimating shading")
        ref_max = float(np.percentile(lum[inside], REF_PCT)) or 1.0
        f = _soft(feats, 1.0 * px_scale, inside)
        if opts.keep_dark_features:
            shading = (1 - f) * shading + f * np.minimum(shading, lum / ref_max)
    else:
        memb, labels, clusters = _albedo_clusters(rgb, lum, inside & ~feats, opts, px_scale)
        lap("clusters", 0.6, "estimating shading")
        refs = np.array([c["ref_luminance"] for c in clusters], np.float32)
        albedo: NDArray[Any] = np.tensordot(memb, refs, axes=([0], [0]))
        if n_feats:
            f = _soft(feats, 1.0 * px_scale, inside)
            own = float(np.percentile(lum[feats], REF_PCT))
            albedo = (1 - f) * albedo + f * (refs.max() if opts.keep_dark_features else own)
        shading = lum / np.maximum(albedo, 1e-4)
    shading = np.clip(shading, 0, SHADING_MAX).astype(np.float32)
    lap("shading", 0.7, "smoothing")

    shading = _bilateral(shading, inside, opts.smoothing, px_scale)
    lap("smoothing", 0.9, "composing")

    tint = _linear(np.asarray(opts.tint_rgb, np.float32) / 255)
    s = np.clip(opts.shading_gain * shading, 0, None) ** opts.shading_gamma
    out_rgb = np.clip(_srgb(tint * s[..., None]) * 255, 0, 255).round().astype(np.uint8)
    out = np.asarray(cutout).copy()
    shown = alpha > 0
    out[shown, :3] = out_rgb[shown]
    clus = np.zeros_like(out)
    clus[..., :3] = PALETTE[labels % len(PALETTE)]
    clus[..., 3] = out[..., 3]
    clus[feats, :3] = 0
    grey = (np.clip(shading / SHADING_MAX, 0, 1) * 255).round().astype(np.uint8)
    shade = np.dstack([grey, grey, grey, out[..., 3]])
    lap("compose", 1.0, "done")

    meta |= {"clusters": clusters, "dark_features": n_feats, "timings": timings}
    return PreprocessResult(
        _png(Image.fromarray(out, "RGBA")),
        _png(Image.fromarray(clus, "RGBA")),
        _png(Image.fromarray(shade, "RGBA")),
        meta,
    )


def _albedo_clusters(
    rgb: F32, lum: F32, fit: NDArray[np.bool_], opts: PreprocessOptions, px_scale: float
) -> tuple[F32, NDArray[np.int64], list[dict[str, Any]]]:
    """Soft memberships (k, H, W), hard labels and per-cluster stats.

    Clusters on denoised colour at WORK_PX at most: chromaticity, plus a little lightness so
    dark brown and white (close in chromaticity once the brown is dark) still separate.
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    h, w = lum.shape
    zoom = min(1.0, WORK_PX / max(h, w))
    small = ndimage.zoom(rgb, (zoom, zoom, 1), order=1) if zoom < 1 else rgb
    small = np.stack([ndimage.median_filter(small[..., i], MEDIAN_PX) for i in range(3)], -1)
    small_fit = ndimage.zoom(fit.astype(np.float32), zoom, order=1) > 0.5 if zoom < 1 else fit
    if not small_fit.any():
        small_fit = np.ones(small_fit.shape, bool)
    feat = _colour_features(small)
    mu, sd = feat[small_fit].mean(0), feat[small_fit].std(0) + 1e-6
    feat = (feat - mu) / sd
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(small_fit.ravel())
    sample = feat.reshape(-1, feat.shape[-1])[rng.choice(idx, min(len(idx), FIT_SAMPLES), False)]

    def km(k: int) -> Any:
        return KMeans(k, n_init=1, random_state=0).fit(sample)

    if opts.n_albedo_clusters == "auto":
        sil = sample[:SIL_SAMPLES]
        scored = []
        for k in range(2, 6):
            if len(np.unique(sample, axis=0)) <= k:
                break
            model = km(k)
            labels_k = model.predict(sil)
            if len(set(labels_k)) > 1:
                scored.append((float(silhouette_score(sil, labels_k)), model))
        top = max((sc for sc, _ in scored), default=0.0)
        model = next((m for sc, m in scored if sc >= top - SIL_TOLERANCE), None) or km(1)
    else:
        model = km(min(opts.n_albedo_clusters, len(np.unique(sample, axis=0))))
    centres = model.cluster_centers_.astype(np.float32)
    k = len(centres)

    if k > 1:
        d2 = ((feat[None] - centres[:, None, None]) ** 2).sum(-1)  # (k, h, w)
        gap = np.sqrt(((centres[:, None] - centres[None]) ** 2).sum(-1))
        width = SOFTNESS * float(gap[gap > 0].min())
        logits = -d2 / (2 * width**2)
        memb = np.exp(logits - logits.max(0))
        if zoom < 1:
            memb = np.stack([_resize(m, (h, w)) for m in memb])
    else:
        memb = np.ones((1, h, w), np.float32)
    memb = np.stack([_soft(m, 2.5 * px_scale, fit) for m in memb]).astype(np.float32)
    memb /= np.maximum(memb.sum(0), 1e-6)
    labels = memb.argmax(0)

    st = int(np.ceil(1 / zoom))  # ratios need no more detail than the clustering had
    refs = _cluster_refs(lum[::st, ::st], labels[::st, ::st], fit[::st, ::st], k, px_scale / st)
    clusters = []
    for i in range(k):
        sel = fit & (labels == i)
        clusters.append(
            {
                "mean_rgb": [round(float(v) * 255) for v in rgb[sel].mean(0)] if sel.any() else [],
                "fraction": round(float(sel.sum() / fit.sum()), 4),
                "ref_luminance": round(float(refs[i]), 5),
            }
        )
    return memb, labels, clusters


def _cluster_refs(
    lum: F32, labels: NDArray[np.int64], fit: NDArray[np.bool_], k: int, px_scale: float
) -> NDArray[np.float64]:
    """Each cluster's lit albedo (as luminance).

    A cluster's 70th percentile alone mixes in how its pixels happen to be lit (the side
    facing the light vs the side away from it). Across a shared boundary both clusters get the
    same light, so the luminance ratio there is their albedo ratio: solve those ratios in log
    space, with the percentiles as a weak prior that also covers clusters without neighbours,
    then anchor the scale to the largest cluster's percentile.
    """
    sel = [fit & (labels == i) for i in range(k)]
    p70 = np.array([np.percentile(lum[m], REF_PCT) if m.any() else 1.0 for m in sel])
    log_p = np.log(np.maximum(p70, 1e-4))
    rows, rhs = [np.eye(k) * PRIOR], list(log_p * PRIOR)
    # Skip the pixels right at the boundary: mixed (fur strands of both colours, the blur).
    gap = max(1, round(BOUNDARY_GAP_PX * px_scale))
    reach = gap + max(1, round(BOUNDARY_PX * px_scale))
    core = [ndimage.binary_erosion(m, np.ones((2 * gap + 1,) * 2, bool)) for m in sel]
    near = [ndimage.binary_dilation(m, np.ones((2 * reach + 1,) * 2, bool)) for m in sel]
    for i in range(k):
        for j in range(i + 1, k):
            bi, bj = core[i] & near[j], core[j] & near[i]
            if min(bi.sum(), bj.sum()) < MIN_BOUNDARY_PX:
                continue
            row = np.zeros(k)
            row[i], row[j] = 1, -1
            ratio = np.median(lum[bi]) / max(float(np.median(lum[bj])), 1e-4)
            rows.append(row[None])
            rhs.append(float(np.log(max(ratio, 1e-4))))
    log_ref = np.linalg.lstsq(np.concatenate(rows), np.array(rhs), rcond=None)[0]
    big = int(np.argmax([m.sum() for m in sel]))
    return np.asarray(np.maximum(np.exp(log_ref - log_ref[big] + log_p[big]), 1e-3), np.float64)


def _dark_features(
    lum: F32, inside: NDArray[np.bool_], max_frac: float
) -> tuple[NDArray[np.bool_], int]:
    """Small blobs, very dark and much darker than the ring around them: eyes, nose. Dark
    specks close together (strands in dark fur) are joined first, so they count as one
    large area, i.e. albedo."""
    dark = inside & (lum < min(float(np.percentile(lum[inside], DARK_PCT)), DARK_ABS))
    lab, n = ndimage.label(ndimage.binary_closing(dark, np.ones((5, 5), bool)) & inside)
    if not n:
        return dark & False, 0
    idx = np.arange(1, n + 1)
    small = ndimage.sum_labels(np.ones_like(lab), lab, idx) <= max_frac * inside.sum()
    ring = ndimage.grey_dilation(lab, size=(7, 7))  # each blob's label spreads into a ring
    ring_mask = (lab == 0) & inside
    ring_mean = ndimage.mean(lum, np.where(ring_mask, ring, 0), idx)
    blob_mean = ndimage.mean(lum, lab, idx)
    contrast = np.nan_to_num(ring_mean, nan=0.0) >= FEATURE_CONTRAST * np.maximum(blob_mean, 1e-4)
    keep = idx[small & contrast]
    return np.isin(lab, keep) & dark, len(keep)


def _bilateral(s: F32, inside: NDArray[np.bool_], strength: float, px_scale: float) -> F32:
    """Bilateral filter that reads and writes only pixels inside the mask."""
    if strength <= 0:
        return s
    sigma_s = max(1.0, (1 + 4 * strength) * px_scale)
    sigma_r = 0.05 + 0.15 * strength
    r = int(np.ceil(2 * sigma_s))
    w_in = inside.astype(np.float32)
    pad = ((r, r), (r, r))
    for _ in range(1 + round(2 * strength)):
        sp, wp = np.pad(s, pad, mode="edge"), np.pad(w_in, pad)
        num = np.zeros_like(s)
        den = np.zeros_like(s)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy * dy + dx * dx > r * r:
                    continue
                sh = sp[r + dy : r + dy + s.shape[0], r + dx : r + dx + s.shape[1]]
                wm = wp[r + dy : r + dy + s.shape[0], r + dx : r + dx + s.shape[1]]
                spatial = (dy * dy + dx * dx) / (2 * sigma_s**2)
                w = wm * np.exp(-spatial - (sh - s) ** 2 / (2 * sigma_r**2))
                num += w * sh
                den += w
        s = np.where(inside, num / np.maximum(den, 1e-6), s).astype(np.float32)
    return s


def _soft(x: NDArray[Any], sigma: float, inside: NDArray[np.bool_]) -> F32:
    """Gaussian blur normalised over the mask, so the background does not leak in."""
    w = inside.astype(np.float32)
    num = ndimage.gaussian_filter(x.astype(np.float32) * w, sigma)
    out = num / np.maximum(ndimage.gaussian_filter(w, sigma), 1e-6)
    return np.where(inside, out, x).astype(np.float32)


def _colour_features(rgb: F32) -> F32:
    """r/(r+g+b), g/(r+g+b), Lab a*, b*, and L*: (H, W, 5)."""
    total = rgb.sum(-1, keepdims=True) + 1e-4
    chroma = (rgb / total)[..., :2]
    xyz = _linear(rgb) @ np.array(
        [[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32
    )
    xyz /= np.array([0.9505, 1.0, 1.089], np.float32)  # D65 white
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    lab = np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1
    )
    return np.asarray(np.concatenate([chroma, lab[..., 1:], lab[..., :1]], -1), np.float32)


def _resize(x: F32, shape: tuple[int, int]) -> F32:
    img = Image.fromarray(x.astype(np.float32), "F").resize(shape[::-1], Image.Resampling.BILINEAR)
    return np.asarray(img, np.float32)


def _linear(srgb: F32) -> F32:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(
        np.float32
    )


def _srgb(lin: F32) -> F32:
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055).astype(
        np.float32
    )


def _luminance(lin: F32) -> F32:
    return (lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.float32)


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()
