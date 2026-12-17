"""Hunyuan3D-2mv spike: the repo's multi-view example at several settings, view subsets, and
the left/right convention test on a synthetic pitcher rendered by mesh/render.py.

    uv run python -m scripts.spike.hunyuan3d_2mv [--quick]
"""

import argparse

import numpy as np
import torch
import trimesh
from PIL import Image

from img2print.adapters import hunyuan3d_2mv as hy
from img2print.core.models import model_manager
from img2print.mesh.render import shaded, silhouette
from img2print.stages.consistency import WORK, _work_mask, align
from scripts.spike._common import THIRD_PARTY, measure, out_dir, save_results

SEED = 12345
SAMPLES = THIRD_PARTY / "Hunyuan3D-2/assets/example_mv_images"
YAWS = (0, 90, 180, 270)


def pitcher() -> trimesh.Trimesh:
    """Asymmetric test object, +Y up: body on the Y axis, handle on +X, spout towards +Z."""
    body = trimesh.creation.cylinder(radius=0.45, height=1.2, sections=48)
    body.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    handle = trimesh.creation.torus(major_radius=0.3, minor_radius=0.07)  # axis +Z
    handle.apply_translation([0.5, 0.05, 0])
    spout = trimesh.creation.cone(radius=0.16, height=0.45, sections=32)  # tip towards +Z
    spout.apply_translation([0, 0.4, 0.35])
    return trimesh.util.concatenate([body, handle, spout])


def l_shape() -> trimesh.Trimesh:
    """Front and back see only a rectangle; only a side view shows that the foot points to the
    front (+Z) and the post stands at the back."""
    post = trimesh.creation.box([0.5, 1.2, 0.3])
    post.apply_translation([0, 0.6, -0.35])
    foot = trimesh.creation.box([0.5, 0.3, 1.0])
    foot.apply_translation([0, 0.15, 0])
    return trimesh.util.concatenate([post, foot])


def iou_table(mesh: trimesh.Trimesh, refs: dict[str, Image.Image]) -> dict[str, dict[int, float]]:
    """IoU of each reference view's mask with the mesh's silhouette from each yaw."""
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    sil = {y: silhouette(v, f, y, 2 * WORK) for y in YAWS}
    return {
        k: {y: round(align(sil[y], _work_mask(img))[0], 3) for y in YAWS} for k, img in refs.items()
    }


def run(
    results: dict, key: str, views: dict, out, steps=50, octree=380, guidance=None
) -> trimesh.Trimesh:
    with measure(results, key):
        mesh = hy.generate_multiview(views, steps, octree, guidance, 20000, SEED, lambda p, m: None)
    mesh.export(out / f"{key.replace('/', '_')}.glb")
    results[key] |= {
        "faces": len(mesh.faces),
        "extents": [round(float(e), 3) for e in mesh.extents],
    }
    torch.cuda.empty_cache()
    return mesh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="convention test only")
    args = ap.parse_args()
    name = "hunyuan3d_2mv"
    out, results = out_dir(name), {}
    with measure(results, "load"):
        model_manager.get(hy.NAME)
    steps = 50

    sample = {
        k: Image.open(SAMPLES / f"1/{k}.png").convert("RGBA") for k in ("front", "left", "back")
    }
    if not args.quick:
        for octree in (256, 380, 512):
            for s in (30, 50):
                run(results, f"sample1/octree{octree}_steps{s}", sample, out, s, octree)
        for subset in (("front",), ("front", "back"), ("front", "left")):
            m = run(
                results, f"sample1/{'+'.join(subset)}", {k: sample[k] for k in subset}, out, steps
            )
            results[f"sample1/{'+'.join(subset)}"]["iou_by_yaw"] = iou_table(m, sample)

    # Convention test: the side render from yaw +90 and from yaw -90, each labelled "left".
    for obj, gt in (("pitcher", pitcher()), ("lshape", l_shape())):
        v, f = np.asarray(gt.vertices, float), np.asarray(gt.faces, np.int64)
        renders = {y: shaded(v, f, y, 512) for y in YAWS}
        refs = {f"yaw{y}": renders[y] for y in YAWS}
        for y, img in renders.items():
            img.save(out / f"{obj}_yaw{y}.png")
        results[f"{obj}_gt_iou_by_yaw"] = iou_table(gt, refs)
        for side in (90, 270):
            views = {"front": renders[0], "left": renders[side], "back": renders[180]}
            m = run(results, f"{obj}/left_from_yaw{side}", views, out, steps)
            results[f"{obj}/left_from_yaw{side}"]["iou_by_yaw"] = iou_table(m, refs)
        m = run(results, f"{obj}/front_only", {"front": renders[0]}, out, steps)
        results[f"{obj}/front_only"]["iou_by_yaw"] = iou_table(m, refs)
    m = run(results, "sample1/front+left+back_default", sample, out, steps)
    results["sample1/front+left+back_default"]["iou_by_yaw"] = iou_table(m, sample)
    save_results(name, results)


if __name__ == "__main__":
    main()
