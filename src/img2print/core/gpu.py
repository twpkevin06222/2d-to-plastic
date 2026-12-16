"""Single asyncio GPU lock + VRAM helpers."""

import asyncio
import logging
import platform
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import torch

from img2print.config import get_settings

log = logging.getLogger(__name__)
GIB = 1024**3

# One GPU job at a time. Held by the request coroutine while the job runs in a worker thread.
_gpu_lock = asyncio.Lock()


def busy() -> bool:
    """True while a GPU job holds the lock; a new job would queue."""
    return _gpu_lock.locked()


def _device() -> torch.device:
    return torch.device(get_settings().device)


@asynccontextmanager
async def gpu_job(name: str = "gpu job") -> AsyncIterator[None]:
    """Serialise GPU work; log duration and peak allocated VRAM of the job."""
    async with _gpu_lock:
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.init()  # type: ignore[no-untyped-call]  # resetting stats before CUDA is initialised raises
            torch.cuda.reset_peak_memory_stats(_device())
        t0 = time.perf_counter()
        try:
            yield
        finally:
            peak = torch.cuda.max_memory_allocated(_device()) / GIB if cuda else 0.0
            log.info("%s: %.2f s, peak VRAM %.2f GB", name, time.perf_counter() - t0, peak)


def vram_info() -> dict[str, Any]:
    """Current VRAM use of the configured device, in GB; {"available": False} without CUDA."""
    if not torch.cuda.is_available():
        return {"available": False}
    dev = _device()
    free, total = torch.cuda.mem_get_info(dev)
    return {
        "available": True,
        "device": str(dev),
        "allocated_gb": round(torch.cuda.memory_allocated(dev) / GIB, 2),
        "reserved_gb": round(torch.cuda.memory_reserved(dev) / GIB, 2),
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated(dev) / GIB, 2),
        "free_gb": round(free / GIB, 2),
        "total_gb": round(total / GIB, 2),
    }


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
            "vram_total_gb": round(props.total_memory / GIB, 2),
        }
    return info
