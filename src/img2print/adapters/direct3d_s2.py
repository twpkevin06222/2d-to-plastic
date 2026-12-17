"""Direct3D-S2 adapter: RGBA cutout -> raw geometry (docs/compat.md, Direct3D-S2)."""

import sys
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Literal, TypeVar

import torch
import trimesh
from PIL import Image

from img2print.config import get_settings
from img2print.core.models import model_manager

NAME = "direct3d_s2"
REPO = Path(__file__).resolve().parents[3] / "third_party/Direct3D-S2"
# Upstream defaults are 50 dense / 30 sparse-512 / 15 sparse-1024 steps; `steps` sets the dense
# count and the sparse ones keep that ratio.
SPARSE_512_RATIO, SPARSE_1024_RATIO = 30 / 50, 15 / 50

T = TypeVar("T")


def load(device: str) -> Any:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))  # not pip-installable: no top-level __init__.py
    from direct3d_s2.pipeline import Direct3DS2Pipeline

    # Its DINOv2 encoder comes from torch.hub: use the pinned copy scripts/download_models.py
    # puts in the weights folder, not GitHub main or ~/.cache/torch.
    torch.hub.set_dir(str(get_settings().model_dir / "torch/hub"))

    pipe = Direct3DS2Pipeline.from_pretrained(
        str(get_settings().model_dir / "Direct3D-S2/direct3d-s2-v-1-1")
    )
    pipe.to(device)
    return pipe


def unload() -> None:
    model_manager.unload(NAME)


def generate(
    rgba: Image.Image,
    resolution: Literal[512, 1024],
    steps: int,
    guidance: float,
    seed: int,
    report: Callable[[float, str], None],
) -> trimesh.Trimesh:
    """Raw mesh: normalised to about [-1, 1], +Y up, 0.7 - 13 M faces. Geometry only."""
    pipe = model_manager.get(NAME)
    import direct3d_s2.pipeline as pipeline_module  # importable once load() set sys.path

    phases = [("dense", steps), ("sparse512", round(steps * SPARSE_512_RATIO))]
    if resolution == 1024:
        phases.append(("sparse1024", round(steps * SPARSE_1024_RATIO)))
    total = sum(n for _, n in phases)
    done = 0

    def tqdm(it: Iterable[T], desc: str = "") -> Iterator[T]:
        # Replaces the tqdm wrapped around each sampling loop, to report every diffusion step.
        nonlocal done
        for x in it:
            yield x
            done += 1
            report(done / total, desc.rstrip(": ").replace(" Sampling", "") + " sampling")

    params = {
        f"{name.replace('sparse', 'sparse_')}_sampler_params": {
            "num_inference_steps": n,
            "guidance_scale": guidance,
        }
        for name, n in phases
    }
    original = pipeline_module.tqdm
    pipeline_module.tqdm = tqdm  # shortcut: module global, fine while one GPU job runs at a time
    try:
        out = pipe(
            rgba,
            sdf_resolution=resolution,
            **params,
            generator=torch.Generator(pipe.device).manual_seed(seed),
            remesh=False,
        )
    finally:
        pipeline_module.tqdm = original
    mesh: trimesh.Trimesh = out["mesh"]
    return mesh


# Estimate is the generation peak (docs/compat.md), not the 6.25 GB of weights, so loading it
# evicts the other models.
model_manager.register(NAME, lambda: load(get_settings().device), est_vram_gb=22.8)
