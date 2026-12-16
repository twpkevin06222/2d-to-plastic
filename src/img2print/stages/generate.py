"""Stage 2: Direct3D-S2 geometry generation -> untextured, decimated, normalised GLB.

Runs on the GPU: the caller holds the GPU lock (core.progress.ndjson_response(gpu=True), or
core.gpu.gpu_job), as for every stage; this function stays sync and lock-free.
"""

import gc
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import pymeshlab
import torch
import trimesh
from numpy.typing import NDArray
from PIL import Image

from img2print.adapters import direct3d_s2
from img2print.config import get_settings


@dataclass
class GenerateResult:
    glb: bytes  # one node, metres, +Y up, centred, height 1
    meta: dict[str, Any]


def generate(
    rgba: Image.Image,
    report: Callable[[float, str], None],
    resolution: Literal[512, 1024] = 512,
    steps: int = 50,
    guidance: float = 7.0,
    seed: int | None = None,
) -> GenerateResult:
    if rgba.mode != "RGBA":
        raise ValueError(f"input must be RGBA (a segment cutout), got {rgba.mode}")
    if rgba.getchannel("A").getextrema()[1] == 0:
        raise ValueError("input alpha is empty: nothing to generate")
    if resolution not in (512, 1024):
        raise ValueError(f"resolution must be 512 or 1024, got {resolution}")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    seed = secrets.randbelow(2**31) if seed is None else seed

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.init()  # type: ignore[no-untyped-call]  # resetting stats before CUDA is initialised raises
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    oom = None
    try:
        raw = direct3d_s2.generate(
            rgba, resolution, steps, guidance, seed, lambda p, m: report(0.85 * p, m)
        )
    except torch.OutOfMemoryError as exc:
        oom = str(exc).splitlines()[0]
    if oom is not None:  # outside the except block, so the traceback's tensors can be freed
        gc.collect()
        torch.cuda.empty_cache()
        hint = " Retry at resolution 512." if resolution == 1024 else ""
        raise torch.OutOfMemoryError(
            f"Direct3D-S2 ran out of GPU memory at resolution {resolution}.{hint} ({oom})"
        )
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1024**3 if cuda else 0.0

    report(0.85, f"decimating {len(raw.faces):,} faces")
    glb, faces, transform = finish(raw, get_settings().generate_max_faces)
    report(1.0, "done")
    return GenerateResult(
        glb,
        {
            "seed": seed,
            "resolution": resolution,
            "raw_faces": len(raw.faces),
            "faces": faces,
            "vram_peak_gb": round(peak, 2),
            "seconds": round(seconds, 1),
            "transform": transform,
        },
    )


def finish(mesh: trimesh.Trimesh, max_faces: int) -> tuple[bytes, int, dict[str, Any]]:
    """Geometry only, decimated to max_faces, centred, height 1; GLB bytes + the transform."""
    v, f = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    if len(f) > max_faces:
        v, f = decimate(v, f, max_faces)
    lo, hi = v.min(0), v.max(0)
    centre = (lo + hi) / 2
    scale = 1.0 / float(hi[1] - lo[1])  # Direct3D-S2 is already +Y up; height along Y
    out = trimesh.Trimesh((v - centre) * scale, f, process=False)  # drops any colour/texture
    transform = {"translate": (-centre).tolist(), "scale": scale, "note": "v' = (v + t) * s"}
    return cast(bytes, out.export(file_type="glb")), len(f), transform


def decimate(
    v: NDArray[np.float64], f: NDArray[np.int64], faces: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(v, f))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, preservetopology=True)
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix()
