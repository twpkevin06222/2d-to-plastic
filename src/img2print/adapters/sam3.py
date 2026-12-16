"""SAM 3 adapter: text, point and box prompts -> candidate masks (docs/compat.md, SAM 3)."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

from img2print.config import get_settings
from img2print.core.models import model_manager

NAME = "sam3"


@dataclass
class Mask:
    mask: NDArray[np.bool_]  # (H, W) bool, original image size
    score: float


def load(device: str) -> Any:
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    # The inst predictor enters bf16 autocast in __init__ and never exits it, leaking into every
    # later model in this thread; our exit restores the previous state.
    with torch.autocast("cuda", enabled=False):
        model = build_sam3_image_model(
            checkpoint_path=str(get_settings().model_dir / "sam3/sam3.pt"),
            load_from_HF=False,
            enable_inst_interactivity=True,  # SAM 1-style point/box predictor
            device=device,
        ).to(device)  # the builder only moves the model for the literal device "cuda"
    return Sam3Processor(model, device=device)


def unload() -> None:
    model_manager.unload(NAME)


def predict(
    image: Image.Image,
    text: str | None = None,
    points: list[tuple[float, float, int]] | None = None,
    box: tuple[float, float, float, float] | None = None,
) -> list[Mask]:
    """Text prompt, or points (x, y, label 1/0) and/or a box (x0, y0, x1, y1) in image pixels."""
    if (text is None) == (points is None and box is None):
        raise ValueError("give either text, or points and/or box")
    processor = model_manager.get(NAME)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = processor.set_image(image.convert("RGB"))
        if text is not None:
            r = processor.set_text_prompt(state=state, prompt=text)
            masks = r["masks"][:, 0].cpu().numpy()
            scores = r["scores"].float().cpu().numpy()
        else:
            pts = np.array([p[:2] for p in points], dtype=np.float32) if points else None
            labels = np.array([p[2] for p in points], dtype=np.int32) if points else None
            masks, scores, _ = processor.model.predict_inst(
                state,
                point_coords=pts,
                point_labels=labels,
                box=None if box is None else np.array(box, dtype=np.float32),
                multimask_output=True,
            )
    return [Mask(m > 0, float(s)) for m, s in zip(masks, scores, strict=True)]


model_manager.register(NAME, lambda: load(get_settings().device), est_vram_gb=4.2)
