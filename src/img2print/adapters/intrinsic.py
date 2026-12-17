"""Marigold intrinsic image decomposition, lighting variant: photo -> albedo, shading, residual
(docs/compat.md, Marigold-IID). Optional: available only when its weights are downloaded."""

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from img2print.config import get_settings
from img2print.core.models import model_manager

NAME = "marigold_iid_lighting"
FOLDER = "marigold-iid-lighting-v1-1"
REF_PCT = 70  # shading is up to scale: the 70th percentile inside the mask becomes 1
STEPS = 4  # the v1-1 default


def available() -> bool:
    return (get_settings().model_dir / FOLDER / "model_index.json").is_file()


def load(device: str) -> Any:
    from diffusers import MarigoldIntrinsicsPipeline

    pipe = MarigoldIntrinsicsPipeline.from_pretrained(  # type: ignore[no-untyped-call]
        str(get_settings().model_dir / FOLDER), variant="fp16", torch_dtype=torch.float16
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def unload() -> None:
    model_manager.unload(NAME)


def shading(cutout: Image.Image) -> NDArray[np.float32]:
    """Shading luminance (H, W), linear, 1 = lit at the 70th percentile inside the alpha."""
    pipe = model_manager.get(NAME)
    rgb = cutout.convert("RGB")  # white under alpha 0, as the segment stage leaves it
    gen = torch.Generator(pipe.device).manual_seed(0)
    out = pipe(rgb, num_inference_steps=STEPS, generator=gen, output_type="np")
    names = pipe.target_properties["target_names"]
    s = np.asarray(out.prediction[names.index("shading")], np.float32)  # (H, W, 3) in [0, 1]
    if pipe.target_properties["shading"].get("prediction_space", "srgb") == "srgb":
        s = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    lum = (s @ np.array([0.2126, 0.7152, 0.0722], np.float32)).astype(np.float32)
    if lum.shape != (cutout.height, cutout.width):
        lum = np.asarray(Image.fromarray(lum, "F").resize(cutout.size, Image.Resampling.BILINEAR))
    inside = np.asarray(cutout.getchannel("A")) > 127
    ref = float(np.percentile(lum[inside], REF_PCT)) if inside.any() else 1.0
    return (lum / max(ref, 1e-4)).astype(np.float32)


model_manager.register(
    NAME, lambda: load(get_settings().device), est_vram_gb=3.0, available=available
)
