import io

import numpy as np
import pytest
import trimesh

from img2print.mesh.units import m_to_mm, yup_to_zup
from img2print.stages.postprocess import PostprocessOptions, postprocess


def glb(*meshes: trimesh.Trimesh) -> bytes:
    return trimesh.Scene(list(meshes)).export(file_type="glb")


def run(mesh_glb: bytes, **opts) -> tuple[trimesh.Trimesh, dict]:
    """Postprocess, then load the output back into the print frame (mm, +Z up)."""
    r = postprocess(mesh_glb, PostprocessOptions(**opts), lambda p, m: None)
    out = trimesh.load(io.BytesIO(r.glb), file_type="glb", force="mesh")
    out = trimesh.Trimesh(yup_to_zup(m_to_mm(out.vertices)), out.faces, process=False)
    return out, r.report


def sphere(r: float = 1.0, at=(0, 0, 0)) -> trimesh.Trimesh:
    m = trimesh.creation.icosphere(subdivisions=4, radius=r)
    m.apply_translation(at)
    return m


def test_sphere_with_hole_gets_filled() -> None:
    s = sphere()
    s.update_faces(np.arange(len(s.faces)) >= 6)  # punch a hole
    assert not s.is_watertight
    out, rep = run(glb(s))
    assert out.is_watertight and rep["watertight"] and rep["is_volume"]
    assert (
        rep["repair"] == "pymeshlab+manifold3d"
        and "not_watertight_after_repair" not in rep["flags"]
    )


def test_floating_debris_removed_and_nodes_merged() -> None:
    debris = sphere(0.05, at=(3, 0, 0))  # volume ratio 1.25e-4
    twin = sphere(at=(0, 0, 3))  # a second real body, in another GLB node
    out, rep = run(glb(sphere(), twin, debris))
    assert rep["components_removed"] == 1 and rep["n_bodies"] == 2
    assert out.body_count == 2


@pytest.mark.parametrize("height", [37.5, 120.0])
def test_scaling_hits_target_height(height: float) -> None:
    out, rep = run(glb(trimesh.creation.box((1.0, 2.0, 0.5))), target_height_mm=height)
    assert abs(out.extents[2] - height) < 0.1  # glTF Y (2.0) is print Z
    assert abs(rep["bbox_mm"][2] - height) < 0.1
    assert abs(out.bounds[0, 2]) < 1e-6  # sits on the plate


def test_target_longest() -> None:
    out, _ = run(glb(trimesh.creation.box((1.0, 2.0, 4.0))), target_longest_mm=50)
    assert abs(out.extents.max() - 50) < 0.1


def test_base_cut_gives_flat_bottom() -> None:
    out, rep = run(glb(sphere()), target_height_mm=50, base_cut_mm=5)
    z = out.vertices[:, 2]
    assert abs(z.min()) < 1e-6 and abs(out.extents[2] - 50) < 0.1
    low = z < 0.1  # everything near the plate is on the plate: a flat cap, no curved remnant
    assert np.all(np.abs(z[low]) < 1e-4) and low.sum() > 10
    # the cap is a disc of radius sqrt(R^2 - (R - d)^2); here R ~ 27.8 mm, d ~ 5.6 mm
    cap = out.area_faces[out.face_normals[:, 2] < -0.999].sum()
    assert cap > 0.8 * np.pi * 15**2
    assert out.is_watertight and rep["base_cut_mm"] == 5


def test_thin_plate_flagged_thick_cube_not() -> None:
    _, rep = run(glb(trimesh.creation.box((100.0, 0.5, 100.0))), target_longest_mm=100)
    assert rep["thin_wall"]["fraction"] > 0.9 and "thin_walls" in rep["flags"]
    faces = rep["thin_wall"]["face_indices"]
    assert faces and max(faces) < rep["faces_after"]
    _, rep = run(glb(trimesh.creation.box((10.0, 10.0, 10.0))), target_longest_mm=20)
    assert rep["thin_wall"]["fraction"] == 0 and "thin_walls" not in rep["flags"]


def test_up_axis_override() -> None:
    out, _ = run(glb(trimesh.creation.box((4.0, 1.0, 1.0))), up_axis="+x", target_longest_mm=40)
    assert out.extents.argmax() == 2  # the long input X now stands up


def test_decimates_to_target() -> None:
    big = trimesh.creation.icosphere(subdivisions=6)  # 81,920 faces
    out, rep = run(glb(big), target_faces=5000)
    assert rep["faces_before"] == 81_920 and len(out.faces) <= 5000 and out.is_watertight


def test_hollow_is_flagged_as_skipped() -> None:
    _, rep = run(glb(sphere()), hollow=True)
    assert "hollow_skipped" in rep["flags"]


@pytest.mark.parametrize(
    "opts",
    [
        {"target_height_mm": 10, "target_longest_mm": 10},
        {"target_height_mm": -1},
        {"up_axis": "up"},
        {"base_cut_mm": -1},
    ],
)
def test_option_validation(opts: dict) -> None:
    with pytest.raises(ValueError):
        PostprocessOptions(**opts)
