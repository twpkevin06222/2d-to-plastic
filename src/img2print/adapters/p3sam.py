"""P3-SAM adapter: automatic parts, or the part under each clicked point (docs/compat.md, P3-SAM).

Licence: Tencent Hunyuan 3D-Part Community (not in the EU, UK or South Korea) + Sonata
CC-BY-NC 4.0 weights: non-commercial in practice.
"""

import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from img2print.config import get_settings
from img2print.core.models import model_manager
from img2print.mesh.labels import nearest_centroid_labels

NAME = "p3sam"
REPO = Path(__file__).resolve().parents[3] / "third_party/Hunyuan3D-Part"
PROMPT_BS = 8  # the default 32 OOMs on 32 GB; 8 -> 12.3 GB, same speed as 16
POINTS = 100_000  # mesh_sam hard-codes this sample count too


def load(device: str) -> Any:
    # AutoMask calls .cuda(): it runs on the current CUDA device, whatever `device` says.
    for p in ("XPart/partgen", "P3-SAM", "P3-SAM/demo"):
        if str(REPO / p) not in sys.path:
            sys.path.insert(0, str(REPO / p))
    from models import sonata

    original = sonata.load
    # build_P3SAM() loads Sonata from the hard-coded download_root '/root/sonata'; only its
    # architecture config is used, p3sam.safetensors overwrites every weight.
    sonata.load = lambda *a, **kw: original(str(get_settings().model_dir / "sonata/sonata.pth"))
    try:
        from auto_mask import AutoMask, Timer

        Timer.STATE = False  # it prints a timing line per step
        return AutoMask(str(get_settings().model_dir / "Hunyuan3D-Part/p3sam/p3sam.safetensors"))
    finally:
        sonata.load = original


def unload() -> None:
    model_manager.unload(NAME)


def auto(mesh: trimesh.Trimesh, seed: int) -> NDArray[np.int64]:
    """Per-face part labels (-1 = unlabelled); P3-SAM chooses the number of parts."""
    model = model_manager.get(NAME)
    from auto_mask import set_seed

    set_seed(seed)
    _, face_ids, out = model.predict_aabb(
        mesh,
        save_path=None,
        show_info=False,
        clean_mesh_flag=False,  # keep our faces, so labels line up with them
        seed=seed,
        is_parallel=False,
        prompt_bs=PROMPT_BS,
    )
    face_ids = np.asarray(face_ids, np.int64)
    if len(face_ids) != len(mesh.faces):
        return nearest_centroid_labels(out.triangles_center, face_ids, mesh.triangles_center)
    return face_ids


Granularity = Literal["small", "medium", "large"]


def points(
    mesh: trimesh.Trimesh,
    clicks: NDArray[np.float64],
    seed: int,
    granularity: Granularity | None = None,
) -> tuple[list[NDArray[np.bool_]], list[list[dict[str, float]]]]:
    """For each clicked point (mesh coordinates), a per-face mask of the part under it, and the
    three candidate masks P3-SAM predicted for it (surface share and predicted IoU, smallest
    first). granularity picks among the candidates by size; None takes the best predicted IoU,
    as P3-SAM's own auto mode does; it matched the auto part under 26 of 28 test clicks."""
    model = model_manager.get(NAME)
    from auto_mask import get_feat, get_mask, normalize_pc

    pts, face_idx = trimesh.sample.sample_surface(mesh, POINTS, seed=seed)
    norm = normalize_pc(pts)
    # get_feat rewrites `norm` in place (Sonata's transform recentres it), and the mask head
    # expects prompts in that rewritten frame, as auto mode's prompts are. So each click is
    # snapped to its nearest sample and prompted with that sample's coordinates afterwards;
    # normalising the clicks separately gave masks that mostly missed them (IoU 0.04 vs 0.84).
    _, nearest = cKDTree(pts).query(clicks)
    feats = get_feat(model.model, norm, mesh.face_normals[face_idx])
    m1, m2, m3, iou = get_mask(model.model, feats, norm, norm[nearest])
    masks = np.stack([m1, m2, m3], axis=-1)  # (N, K, 3), three granularities per click
    by_size = np.argsort(masks.mean(axis=0), axis=-1)  # (K, 3), smallest first
    if granularity is None:
        pick = iou.argmax(axis=-1)
    else:
        pick = by_size[:, ["small", "medium", "large"].index(granularity)]
    centroids = mesh.triangles_center
    out = [
        nearest_centroid_labels(pts, masks[:, k, pick[k]].astype(np.int64), centroids) > 0
        for k in range(len(clicks))
    ]
    info = [
        [
            {"share": round(float(masks[:, k, j].mean()), 4), "iou": round(float(iou[k, j]), 3)}
            for j in by_size[k]
        ]  # fmt: skip
        for k in range(len(clicks))
    ]
    return out, info


model_manager.register(NAME, lambda: load(get_settings().device), est_vram_gb=12.3)
