import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from img2print.stages.segment import SegmentPrompt, segment

IMAGES = Path(__file__).parents[1] / "fixtures/images"


@pytest.mark.gpu
def test_segment_mug_real_models() -> None:
    r = segment(Image.open(IMAGES / "mug.jpg"), SegmentPrompt(text="mug"), lambda p, m: None)
    alpha = np.asarray(Image.open(io.BytesIO(r.rgba_png)))[..., 3]
    assert alpha.shape == (518, 518)
    assert r.candidates[r.chosen].score > 0.9
    assert ((alpha > 0) & (alpha < 26)).sum() < 0.01 * alpha.size  # no faint-alpha haze
    assert alpha[16:-16, 16:-16].any() and not alpha[:10].any()  # framed with a margin
    mask = np.asarray(Image.open(io.BytesIO(r.mask_png))) > 0
    holes, n = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    # SAM 3 leaves the coffee surface as a hole; only the handle's should remain.
    assert n == 1 and (holes > 0).sum() > 5000
