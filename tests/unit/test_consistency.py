import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from img2print.adapters.hunyuan3d_2mv import VIEW_YAW
from img2print.mesh.render import shaded
from img2print.stages.consistency import check


def l_shape() -> trimesh.Trimesh:
    """An L in the side profile: a tall post at the back (-Z), a foot pointing to the front
    (+Z). The left and right views are mirror images of each other."""
    post = trimesh.creation.box([0.4, 1.2, 0.3])
    post.apply_translation([0, 0.6, -0.35])
    foot = trimesh.creation.box([0.4, 0.3, 1.0])
    foot.apply_translation([0, 0.15, 0])
    return trimesh.util.concatenate([post, foot])


def masks_of(mesh: trimesh.Trimesh, labels: dict[str, str]) -> dict:
    """label -> the cutout of the mesh seen from the view `labels[label]` (an RGBA render)."""
    v, f = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    return {k: shaded(v, f, VIEW_YAW[seen], 300) for k, seen in labels.items()}


def glb(mesh: trimesh.Trimesh) -> bytes:
    return mesh.export(file_type="glb")


ALL = {v: v for v in ("front", "left", "back", "right")}


@pytest.mark.parametrize("mesh", [trimesh.creation.box([0.6, 1.0, 0.3]), l_shape()])
def test_correct_labels_agree(mesh: trimesh.Trimesh) -> None:
    r = check(glb(mesh), masks_of(mesh, ALL))
    assert set(r.views) == set(ALL)
    for view in r.views.values():
        assert view["iou"] > 0.95 and view["verdict"] == "ok"
        assert Image.open(io.BytesIO(view["overlay_png"])).size == (256, 256)
    assert r.verdict == "ok" and r.hint is None


def test_swapped_side_labels_are_detected() -> None:
    mesh = l_shape()
    r = check(glb(mesh), masks_of(mesh, {"front": "front", "left": "right", "right": "left"}))
    assert r.views["left"]["swapped_iou"] > r.views["left"]["iou"] + 0.05
    assert r.hint == "side view labels may be swapped"
    assert r.verdict in ("check", "bad")
    assert r.views["front"]["verdict"] == "ok"


def test_plain_mask_and_empty_mask() -> None:
    mesh = trimesh.creation.box([0.6, 1.0, 0.3])
    mask = Image.new("L", (120, 200))
    mask.paste(255, (30, 50, 90, 150))  # 60 x 100, like the box's front
    assert check(glb(mesh), {"front": mask}).views["front"]["iou"] > 0.95
    with pytest.raises(ValueError, match="empty"):
        check(glb(mesh), {"front": Image.new("L", (10, 10))})
