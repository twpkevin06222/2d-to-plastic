"""Hunyuan3D-2mv on the GPU: the left/right convention (docs/compat.md) and a real view set."""

import io
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from img2print.adapters import hunyuan3d_2mv as hy
from img2print.config import get_settings
from img2print.mesh.render import shaded
from img2print.stages.consistency import check
from img2print.stages.generate import generate
from scripts.spike.hunyuan3d_2mv import l_shape

MULTIVIEW = Path(__file__).parents[1] / "fixtures/multiview"
SEED = 1  # the model prefers this L's foot pointing back; seed 1 follows the views (compat.md)


@pytest.mark.gpu
@pytest.mark.parametrize(("side_yaw", "foot_forward"), [(90, True), (-90, False)])
def test_left_view_is_the_camera_on_plus_x(side_yaw: float, foot_forward: bool) -> None:
    """An L whose foot points to the front only shows that from the side. Labelled "left", the
    render from yaw +90 rebuilds it as is; the render from yaw -90 rebuilds it mirrored."""
    gt = l_shape()
    v, f = np.asarray(gt.vertices, float), np.asarray(gt.faces, np.int64)
    views = {"front": shaded(v, f, 0, 512), "left": shaded(v, f, side_yaw, 512)}
    r = generate(views, lambda p, m: None, seed=SEED, generator="hunyuan3d_2mv")
    truth = check(r.glb, {"left": shaded(v, f, hy.VIEW_YAW["left"], 512)}).views["left"]
    assert (truth["iou"] > truth["swapped_iou"] + 0.2) == foot_forward, truth


@pytest.mark.gpu
def test_real_view_set() -> None:
    folder = MULTIVIEW / "hy_sample1"
    views = {k: Image.open(folder / f"{k}.png") for k in ("front", "left", "back")}
    r = generate(views, lambda p, m: None, seed=42)
    assert r.meta["generator"] == "hunyuan3d_2mv"
    assert r.meta["views_used"] == ["front", "left", "back"]
    mesh = trimesh.load(io.BytesIO(r.glb), file_type="glb", force="mesh")
    assert 0 < len(mesh.faces) <= get_settings().generate_max_faces
    assert mesh.extents[1] == pytest.approx(1.0)
    c = check(r.glb, views)
    assert c.hint is None and all(x["iou"] > 0.8 for x in c.views.values()), c.views
