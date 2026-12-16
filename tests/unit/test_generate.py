import io

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

from img2print.adapters import direct3d_s2
from img2print.stages import generate as gen
from img2print.stages.generate import generate


def sphere() -> trimesh.Trimesh:
    """High-res sphere (327,680 faces), off-centre, radius 0.8, with vertex colours."""
    m = trimesh.creation.icosphere(subdivisions=7, radius=0.8)
    m.apply_translation([0.3, -0.2, 0.1])
    m.visual.vertex_colors = np.tile([255, 0, 0, 255], (len(m.vertices), 1))
    return m


def cutout() -> Image.Image:
    a = np.zeros((64, 64), np.uint8)
    a[16:48, 16:48] = 255
    return Image.fromarray(np.dstack([np.full((64, 64, 3), 128, np.uint8), a]), "RGBA")


def load_glb(data: bytes) -> trimesh.Scene:
    return trimesh.load(io.BytesIO(data), file_type="glb", force="scene")


def test_finish_decimates_normalises_and_drops_colour() -> None:
    glb, faces, t = gen.finish(sphere(), max_faces=20_000)
    scene = load_glb(glb)
    assert len(scene.geometry) == 1  # one node = one part
    mesh = next(iter(scene.geometry.values()))
    assert faces == len(mesh.faces) <= 20_000 and faces > 15_000
    lo, hi = mesh.bounds
    assert np.allclose((lo + hi) / 2, 0, atol=1e-6)
    assert hi[1] - lo[1] == pytest.approx(1.0)
    assert mesh.extents == pytest.approx([1, 1, 1], abs=0.01)  # still a sphere
    assert mesh.visual.kind is None  # geometry only
    # the recorded transform maps the input bbox centre to the origin
    assert np.allclose((np.array([0.3, -0.2, 0.1]) + t["translate"]) * t["scale"], 0, atol=1e-3)


def test_finish_keeps_small_meshes() -> None:
    _, faces, _ = gen.finish(sphere(), max_faces=1_000_000)
    assert faces == 327_680


def test_generate_with_mocked_model(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake(rgba, resolution, steps, guidance, seed, report):
        seen.update(resolution=resolution, seed=seed)
        report(0.5, "dense sampling")
        return sphere()

    monkeypatch.setattr(direct3d_s2, "generate", fake)
    events: list[float] = []
    r = generate(cutout(), lambda p, m: events.append(p), resolution=1024, seed=7)
    assert seen == {"resolution": 1024, "seed": 7}
    assert r.meta["seed"] == 7 and r.meta["raw_faces"] == 327_680
    assert set(r.meta) >= {"seed", "resolution", "raw_faces", "faces", "vram_peak_gb", "seconds"}
    assert events == sorted(events) and events[-1] == 1.0
    assert generate(cutout(), lambda p, m: None).meta["seed"] >= 0  # random seed returned


def test_oom_at_1024_suggests_512(monkeypatch: pytest.MonkeyPatch) -> None:
    def oom(*args):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB")

    monkeypatch.setattr(direct3d_s2, "generate", oom)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    with pytest.raises(torch.OutOfMemoryError, match="Retry at resolution 512"):
        generate(cutout(), lambda p, m: None, resolution=1024)


@pytest.mark.parametrize(
    "image",
    [
        Image.new("RGB", (8, 8)),  # no alpha
        Image.new("RGBA", (8, 8), (255, 255, 255, 0)),  # empty alpha
    ],
)
def test_rejects_bad_input(image: Image.Image) -> None:
    with pytest.raises(ValueError):
        generate(image, lambda p, m: None)
