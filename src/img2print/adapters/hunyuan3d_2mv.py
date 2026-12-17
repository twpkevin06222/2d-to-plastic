"""Hunyuan3D-2mv adapter: 1 - 4 RGBA views -> raw geometry (docs/compat.md, Hunyuan3D-2mv)."""

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch
import trimesh
from PIL import Image

from img2print.config import get_settings
from img2print.core.models import model_manager

NAME = "hunyuan3d_2mv"
REPO = Path(__file__).resolve().parents[3] / "third_party/Hunyuan3D-2"
SUBFOLDER = "hunyuan3d-dit-v2-mv"

ViewName = Literal["front", "left", "back", "right"]
VIEWS: tuple[ViewName, ...] = ("front", "left", "back", "right")
# Our names are the pipeline's keys (MVImageProcessorV2.view2idx: front 0, left 1, back 2,
# right 3). "left" is the camera's position, not the image side: the photographer steps a
# quarter turn to their right and photographs the object's own left side (docs/compat.md,
# measured with the repo's sample set and a synthetic L-shape). VIEW_YAW is each view's camera
# yaw in the output frame (mesh/render.py): +Y up, front camera on +Z, left camera on +X.
PIPELINE_KEY: dict[ViewName, str] = {v: v for v in VIEWS}
VIEW_YAW: dict[ViewName, float] = {"front": 0.0, "left": 90.0, "back": 180.0, "right": -90.0}


def available() -> bool:
    return (get_settings().model_dir / "Hunyuan3D-2mv" / SUBFOLDER / "config.yaml").exists()


def dinov2_keys_v5(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The checkpoint's DINOv2 keys (transformers 4 layout) in the transformers 5 layout:
    query/key/value/output.dense -> q/k/v/o_proj, and the fused SwiGLU weights_in (gate rows
    first, then up) -> gate_proj + up_proj, weights_out -> down_proj."""
    out = {}
    for k, v in sd.items():
        k = k.replace(".attention.attention.query.", ".attention.q_proj.")
        k = k.replace(".attention.attention.key.", ".attention.k_proj.")
        k = k.replace(".attention.attention.value.", ".attention.v_proj.")
        k = k.replace(".attention.output.dense.", ".attention.o_proj.")
        k = k.replace(".mlp.weights_out.", ".mlp.down_proj.")
        if ".mlp.weights_in." in k:
            gate, up = v.chunk(2, dim=0)
            out[k.replace("weights_in", "gate_proj")] = gate
            out[k.replace("weights_in", "up_proj")] = up
            continue
        out[k] = v
    return out


def load(device: str) -> Any:
    """As upstream's Hunyuan3DDiTPipeline.from_single_file, but with the image encoder's keys
    converted for transformers 5 (docs/compat.md)."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))  # path import: its setup.py pulls gradio, rembg, onnxruntime
    import safetensors.torch
    import yaml
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import instantiate_from_config

    folder = get_settings().model_dir / "Hunyuan3D-2mv" / SUBFOLDER
    config = yaml.safe_load((folder / "config.yaml").read_text())
    ckpt: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in safetensors.torch.load_file(folder / "model.fp16.safetensors").items():
        part, rest = key.split(".", 1)
        ckpt.setdefault(part, {})[rest] = value
    parts = {
        name: instantiate_from_config(config[name]) for name in ("model", "vae", "conditioner")
    }
    parts["model"].load_state_dict(ckpt["model"])
    parts["vae"].load_state_dict(ckpt["vae"], strict=False)  # strict=False as upstream
    parts["conditioner"].load_state_dict(dinov2_keys_v5(ckpt["conditioner"]))
    return Hunyuan3DDiTFlowMatchingPipeline(
        **parts,
        scheduler=instantiate_from_config(config["scheduler"]),
        image_processor=instantiate_from_config(config["image_processor"]),
        device=device,
        dtype=torch.float16,
    )


def unload() -> None:
    model_manager.unload(NAME)


def generate_multiview(
    views: dict[ViewName, Image.Image],
    steps: int,
    octree_resolution: int,
    guidance: float | None,
    num_chunks: int,
    seed: int,
    report: Callable[[float, str], None],
) -> trimesh.Trimesh:
    """Raw mesh, as the pipeline returns it: +Y up, the front view seen from +Z, about [-1, 1].
    Geometry only.
    The pipeline recentres and pads each view itself, so pass cutouts as they are."""
    pipe = model_manager.get(NAME)

    def step(i: int, t: Any, out: Any) -> None:
        report(0.9 * (i + 1) / steps, "diffusion sampling")

    kw = {} if guidance is None else {"guidance_scale": guidance}
    meshes = pipe(
        image={PIPELINE_KEY[k]: img.convert("RGBA") for k, img in views.items()},
        num_inference_steps=steps,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        generator=torch.Generator(pipe.device).manual_seed(seed),
        output_type="trimesh",
        enable_pbar=False,
        callback=step,
        callback_steps=1,
        **kw,
    )
    if meshes[0] is None:
        raise RuntimeError("Hunyuan3D-2mv found no surface (marching cubes failed)")
    report(1.0, "surface extracted")
    mesh: trimesh.Trimesh = meshes[0]
    return mesh


model_manager.register(
    NAME, lambda: load(get_settings().device), est_vram_gb=7.0, available=available
)
