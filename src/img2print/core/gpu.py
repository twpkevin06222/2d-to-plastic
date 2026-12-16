"""Single asyncio GPU lock + VRAM helpers."""

import asyncio
import platform
from typing import Any

import torch

gpu_lock = asyncio.Lock()


def gpu_info() -> dict[str, Any]:
    """Python/torch/CUDA versions and GPU details; `gpu` is None when CUDA is unavailable."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": props.name,
            "compute_capability": f"sm_{props.major}{props.minor}",
            "vram_total_gb": round(props.total_memory / 1024**3, 2),
        }
    return info
