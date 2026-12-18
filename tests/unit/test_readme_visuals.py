import numpy as np
import pytest
import trimesh
from PIL import Image

pytest.importorskip("pyvista")  # the models group, not installed in CI
from scripts.readme_visuals import load, tile, turntable, view_half  # noqa: E402


def glb(mesh: trimesh.Trimesh) -> bytes:
    return mesh.export(file_type="glb")


def test_tile_crops_to_the_cutout_and_centres_it() -> None:
    img = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    img.paste((255, 0, 0, 255), (10, 10, 30, 30))  # a 20 px square near the corner
    t = np.asarray(tile(img, 100))
    assert t.shape == (100, 100, 3)
    assert tuple(t[50, 50]) == (255, 0, 0) and tuple(t[2, 2]) == (255, 255, 255)


def test_load_stands_the_mesh_on_the_turntable_axis() -> None:
    box = trimesh.creation.box([1.0, 2.0, 0.5])
    box.apply_translation([3.0, 4.0, -5.0])
    pts = load(glb(box)).points
    assert pts[:, 1].min() == pytest.approx(0)
    assert (pts.min(0) + pts.max(0))[[0, 2]] == pytest.approx([0, 0])


def test_turntable_frames_are_equal_and_show_every_mesh() -> None:
    meshes = {
        "a": load(glb(trimesh.creation.box([1, 2, 1]))),
        "b": load(glb(trimesh.creation.icosphere())),
    }
    frames = turntable(meshes, frames=4, size=64)
    assert len(frames) == 4 and len({f.size for f in frames}) == 1
    a = np.asarray(frames[0].convert("L"))
    half = a.shape[1] // 2
    assert (a[:, :half] < 250).any() and (a[:, half:] < 250).any()  # each panel has a mesh


def test_a_shared_scale_keeps_sizes_comparable_across_turntables() -> None:
    small = load(glb(trimesh.creation.box([1, 1, 1])))
    big = load(glb(trimesh.creation.box([2, 2, 2])))
    shared = view_half([small, big])

    def covered(half: float | None) -> int:
        frame = turntable({"m": small}, frames=1, size=64, half=half)[0]
        return int((np.asarray(frame.convert("L")) < 250).sum())

    assert covered(shared) < covered(None)  # drawn at the big box's scale, so smaller
