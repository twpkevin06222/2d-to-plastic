"""BiRefNet_HR-matting adapter: photo + coarse mask -> alpha matte (docs/compat.md, BiRefNet)."""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from img2print.config import get_settings
from img2print.core.models import model_manager

NAME = "birefnet_hr_matting"
SIZE = 2048  # HR-matting was trained at 2048x2048
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load(device: str) -> Any:
    from transformers import AutoModelForImageSegmentation

    torch.set_float32_matmul_precision("high")
    model = AutoModelForImageSegmentation.from_pretrained(
        str(get_settings().model_dir / "BiRefNet_HR-matting"), trust_remote_code=True
    )
    return model.to(device).eval().half()


def unload() -> None:
    model_manager.unload(NAME)


def refine(image: Image.Image, coarse_mask: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Alpha (H, W) float32 in [0, 1], matted on the mask's bbox (+15% margin), 0 outside it."""
    h, w = coarse_mask.shape
    ys, xs = np.nonzero(coarse_mask)
    if len(ys) == 0:
        return np.zeros((h, w), np.float32)
    m = int(0.15 * max(ys.max() - ys.min(), xs.max() - xs.min()))
    x0, y0 = max(xs.min() - m, 0), max(ys.min() - m, 0)
    x1, y1 = min(xs.max() + m + 1, w), min(ys.max() + m + 1, h)

    model = model_manager.get(NAME)
    crop = (
        image.convert("RGB").crop((x0, y0, x1, y1)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    )
    x = torch.from_numpy(np.asarray(crop)).permute(2, 0, 1).float() / 255
    x = ((x - MEAN) / STD).unsqueeze(0).to(next(model.parameters()).device).half()
    with torch.no_grad():
        a = model(x)[-1].sigmoid()[0, 0].float().cpu().numpy()
    a_img = Image.fromarray(a).resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
    alpha = np.zeros((h, w), np.float32)
    alpha[y0:y1, x0:x1] = np.clip(np.asarray(a_img), 0, 1)
    return alpha


model_manager.register(NAME, lambda: load(get_settings().device), est_vram_gb=5.0)
