import io

import numpy as np
import pytest
from PIL import Image

from img2print.adapters import matting, sam3
from img2print.stages import segment as seg
from img2print.stages.segment import SegmentPrompt, segment

W, H, CX, CY, R = 200, 150, 120, 70, 30


def disc(w: int = W, h: int = H) -> np.ndarray:
    yy, xx = np.mgrid[:h, :w]
    return (xx - CX) ** 2 + (yy - CY) ** 2 <= R**2


def photo() -> Image.Image:
    rgb = np.full((H, W, 3), 230, np.uint8)
    rgb[disc()] = (200, 30, 30)
    return Image.fromarray(rgb)


def png(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)))


@pytest.fixture
def mocked(monkeypatch: pytest.MonkeyPatch) -> dict:
    calls: dict = {}
    noisy = np.zeros((H, W), bool)
    noisy[5:10, 5:10] = True  # stray blob, removed by cleanup

    def predict(image, text=None, points=None, box=None):
        calls["sam3"] = {"text": text, "points": points, "box": box}
        return [sam3.Mask(disc() | noisy, 0.9), sam3.Mask(np.zeros((H, W), bool), 0.5)]

    def refine(image, coarse_mask):
        calls.setdefault("refine", []).append(coarse_mask)
        return np.maximum(disc(), 0.05).astype(np.float32)  # faint noise everywhere, gated

    monkeypatch.setattr(sam3, "predict", predict)
    monkeypatch.setattr(matting, "refine", refine)
    return calls


def test_text_prompt_produces_framed_rgba(mocked: dict) -> None:
    r = segment(photo(), SegmentPrompt(text="disc"), lambda pct, msg: None)

    assert mocked["sam3"]["text"] == "disc"
    out = png(r.rgba_png)
    assert out.shape == (518, 518, 4)
    assert tuple(out[259, 259]) == (200, 30, 30, 255)  # disc centre, opaque
    assert out[0, 0, 3] == 0 and tuple(out[0, 0, :3]) == (255, 255, 255)
    # Direct3D-S2 crops at alpha > 0: ungated noise would reach the frame edge; 16 px margin
    # minus bilinear blur of the 8x upscale.
    x0, y0, x1, y1 = Image.fromarray(out[..., 3]).getbbox()
    assert min(x0, y0) >= 8 and max(x1, y1) <= 518 - 8
    assert r.bbox == (CX - R, CY - R, CX + R + 1, CY + R + 1)  # stray blob not included
    mask = png(r.mask_png)
    assert mask.shape == (H, W) and not mask[5:10, 5:10].any()
    assert r.chosen == 0 and [c.score for c in r.candidates] == [0.9, 0.5]
    assert all(max(png(c.preview_png).shape) <= seg.PREVIEW_PX for c in r.candidates)


def test_frame_centres_with_margin() -> None:
    alpha = np.zeros((H, W), np.float32)
    alpha[20:60, 50:150] = 1  # 100 x 40 object
    out, box, scale = seg.frame(photo(), alpha, size=100, margin=0.1)
    assert box == (50, 20, 150, 60)
    assert scale == pytest.approx(100 / 125)  # side = 100 / (1 - 2 * 0.1)
    x0, y0, x1, y1 = Image.fromarray(np.asarray(out)[..., 3]).getbbox()
    assert abs(x0 - 10) <= 1 and abs(x1 - 90) <= 1  # 10 px margin, +-1 px resampling
    assert abs((y0 + y1) / 2 - 50) <= 1  # vertically centred


def test_clean_mask_keeps_largest_and_fills_holes_by_matte() -> None:
    m = np.zeros((100, 100), bool)
    m[10:90, 10:90] = True
    m[0:3, 95:98] = True  # stray component
    m[20:22, 20:22] = False  # tiny hole: filled
    m[30:50, 30:50] = False  # big hole, matte says object: filled
    m[60:80, 60:80] = False  # big hole, matte says background: kept (a handle)
    matte = np.ones((100, 100), np.float32)
    matte[60:80, 60:80] = 0
    out = seg.clean_mask(m, matte)
    assert not out[0:3, 95:98].any()
    assert out[20:22, 20:22].all() and out[30:50, 30:50].all()
    assert not out[60:80, 60:80].any()


def test_band_alpha_uses_matte_only_near_the_edge() -> None:
    mask = disc()
    matte = np.full((H, W), 0.5, np.float32)
    matte[0, 0] = 0.05
    alpha = seg.band_alpha(mask, matte)
    assert alpha[CY, CX] == 1  # deep inside
    assert alpha[CY, CX + R] == pytest.approx(0.5)  # on the edge
    assert alpha[0, 0] == 0 and alpha[CY, 5] == 0  # far outside


def test_pick() -> None:
    a, b = np.zeros((10, 10), bool), np.zeros((10, 10), bool)
    a[:5], b[5:] = True, True
    cands = [sam3.Mask(a, 0.9), sam3.Mask(b, 0.6)]
    assert seg.pick(cands, None, None) == 0
    assert seg.pick(cands, [(2, 8, 1), (2, 2, 0)], None) == 1  # contains the positive click
    assert seg.pick(cands, None, 1) == 1
    with pytest.raises(ValueError):
        seg.pick(cands, None, 2)


def test_auto_prompts_sam_with_salient_box(mocked: dict) -> None:
    segment(photo(), SegmentPrompt(), lambda pct, msg: None)
    assert mocked["refine"][0].all()  # saliency pass on the whole image
    assert mocked["sam3"]["box"] == (CX - R, CY - R, CX + R + 1, CY + R + 1)


def test_exif_orientation_is_applied(mocked: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees on display
    photo().rotate(90, expand=True).save(buf, "JPEG", exif=exif)
    seen = {}

    def predict(image, **kw):
        seen["size"] = image.size
        return [sam3.Mask(disc(*image.size), 1.0)]

    monkeypatch.setattr(sam3, "predict", predict)
    segment(Image.open(buf), SegmentPrompt(text="disc"), lambda pct, msg: None)
    assert seen["size"] == (W, H)


def test_prompt_validation() -> None:
    with pytest.raises(ValueError):
        SegmentPrompt(text="mug", box=(0, 0, 1, 1))
    with pytest.raises(ValueError):
        SegmentPrompt(text=" ")
