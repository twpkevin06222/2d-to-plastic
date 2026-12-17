import io

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from img2print.stages.preprocess import PreprocessOptions, options_hash, preprocess

N = 256
C, R = N / 2, N * 0.4
BROWN, WHITE = (0.45, 0.25, 0.12), (0.92, 0.90, 0.86)  # linear albedos
TEAL = (0.55, 1.0, 0.95)  # linear light colour
CLASSICAL = PreprocessOptions(mode="shading_classical")


def sphere(
    light: tuple[float, float, float] = (1.0, 1.0, 1.0),
    paint: np.ndarray | None = None,
    paint_rgb: tuple[float, float, float] = BROWN,
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """Lambertian sphere, white with `paint` (default: the left half) in paint_rgb.
    Returns the RGBA cutout, the ground-truth shading and the mask."""
    yy, xx = np.mgrid[:N, :N]
    x, y = (xx - C) / R, (yy - C) / R
    mask = x**2 + y**2 < 1
    z = np.sqrt(np.clip(1 - x**2 - y**2, 0, 1))
    light_dir = np.array([-0.4, -0.5, 0.77]) / np.linalg.norm([-0.4, -0.5, 0.77])
    shade = 0.15 + 0.85 * np.clip(np.stack([x, y, z], -1) @ light_dir, 0, 1)
    paint = (xx < C) if paint is None else paint
    albedo = np.where(paint[..., None], paint_rgb, WHITE)
    lin = albedo * shade[..., None] * np.array(light)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - 0.055)
    rgba = np.dstack([np.clip(srgb, 0, 1) * 255, mask * 255]).round().astype(np.uint8)
    rgba[~mask, :3] = 255
    return Image.fromarray(rgba, "RGBA"), shade, mask


def run(img: Image.Image, opts: PreprocessOptions = CLASSICAL) -> tuple[np.ndarray, dict]:
    r = preprocess(img, opts, lambda p, m: None)
    return np.asarray(Image.open(io.BytesIO(r.rgba_png))), r.meta


def lum(rgba: np.ndarray) -> np.ndarray:
    return rgba[..., :3].astype(float) @ [0.2126, 0.7152, 0.0722]


def boundary_step(rgba: np.ndarray, shade: np.ndarray) -> float:
    """Relative step in linear luminance / true shading across the colour boundary (x = C)."""
    v = rgba[..., :3] / 255
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]
    ratio = lin / shade
    rows = slice(int(C - R * 0.6), int(C + R * 0.6))
    left, right = ratio[rows, int(C) - 6], ratio[rows, int(C) + 6]
    return float(np.abs(left - right).mean() / ratio[rows, int(C) - 6 : int(C) + 7].mean())


def assert_boundary_gone(out: np.ndarray, shade: np.ndarray, mask: np.ndarray) -> None:
    assert boundary_step(out, shade) < 0.03
    y = lum(out)
    inner = mask & (np.hypot(*np.mgrid[:N, :N] - C) < R * 0.9)
    assert np.corrcoef(y[inner], shade[inner])[0, 1] > 0.95


def test_two_colour_boundary_is_removed_and_shading_kept() -> None:
    img, shade, mask = sphere()
    assert boundary_step(np.asarray(img), shade) > 0.5  # the input has a real step
    out, meta = run(img)
    assert_boundary_gone(out, shade, mask)
    assert len(meta["clusters"]) == 2  # auto


def test_coloured_light_still_separates() -> None:
    img, shade, mask = sphere(light=TEAL)
    out, meta = run(img)
    assert_boundary_gone(out, shade, mask)


def eyes() -> np.ndarray:
    yy, xx = np.mgrid[:N, :N]
    return ((xx - 100) ** 2 + (yy - 110) ** 2 < 16) | ((xx - 150) ** 2 + (yy - 110) ** 2 < 16)


def test_small_dark_features_are_kept_or_normalised() -> None:
    img, _, mask = sphere(paint=eyes(), paint_rgb=(0.004, 0.004, 0.004))
    e = eyes()
    ring = mask & ~e & (np.hypot(*(np.mgrid[:N, :N] - np.array([110, 100])[:, None, None])) < 12)
    kept, meta = run(img)
    assert meta["dark_features"] == 2
    assert lum(kept)[e].mean() < 0.3 * lum(kept)[ring].mean()
    gone, meta = run(img, CLASSICAL.model_copy(update={"keep_dark_features": False}))
    assert lum(gone)[e].mean() > 0.6 * lum(gone)[ring].mean()


def test_large_dark_patch_is_albedo() -> None:
    yy, xx = np.mgrid[:N, :N]
    patch = (xx > C) & (yy > C)  # a quarter of the sphere, far above max area
    img, shade, mask = sphere(paint=patch, paint_rgb=(0.03, 0.015, 0.008))  # dark brown
    out, meta = run(img)
    assert meta["dark_features"] == 0
    y = lum(out)
    band = mask & (np.abs(xx - C) > 8) & (np.abs(yy - C) > 8) & (np.hypot(xx - C, yy - C) < R * 0.8)
    inside, outside = band & patch, band & ~patch
    # normalised: the patch looks like its neighbours under the same light, not black
    assert y[inside].mean() > 0.5 * y[outside & (xx > C)].mean()


def test_output_keeps_size_framing_and_alpha() -> None:
    img, _, _ = sphere()
    out, _ = run(img)
    a = np.asarray(img)
    assert out.shape == a.shape
    assert (out[..., 3] == a[..., 3]).all()
    assert (out[a[..., 3] == 0, :3] == 255).all()  # white under transparent, as segment leaves


def test_none_is_identity() -> None:
    img, _, _ = sphere()
    r = preprocess(img, PreprocessOptions(), lambda p, m: None)
    assert (np.asarray(Image.open(io.BytesIO(r.rgba_png))) == np.asarray(img)).all()
    assert r.clusters_png is None and r.shading_png is None


def test_rejects_empty_alpha_and_bad_options() -> None:
    with pytest.raises(ValueError, match="alpha"):
        preprocess(Image.new("RGBA", (8, 8)), CLASSICAL, lambda p, m: None)
    with pytest.raises(ValueError, match="alpha"):
        preprocess(Image.new("RGB", (8, 8)), CLASSICAL, lambda p, m: None)
    for bad in [
        {"smoothing": 2},
        {"tint_rgb": [300, 0, 0]},
        {"n_albedo_clusters": 9},
        {"mode": "x"},
        {"what": 1},
    ]:
        with pytest.raises(ValidationError):
            PreprocessOptions.model_validate(bad)
    assert PreprocessOptions.model_validate({"n_albedo_clusters": 3}).n_albedo_clusters == 3


def test_options_hash_ignores_nothing_but_changes_with_options() -> None:
    a = options_hash(CLASSICAL)
    assert a == options_hash(PreprocessOptions(mode="shading_classical"))
    assert a != options_hash(CLASSICAL.model_copy(update={"smoothing": 0.2}))
