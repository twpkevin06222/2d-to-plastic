import io

import numpy as np
import pytest
import torch
import trimesh
from PIL import Image

from img2print.adapters import direct3d_s2, hunyuan3d_2mv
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


def views_fake(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Both adapters faked; returns what each was called with."""
    seen: dict = {}

    def d3d(rgba, resolution, steps, guidance, seed, report):
        seen["direct3d_s2"] = {"front": rgba, "guidance": guidance}
        return sphere()

    def hy(views, steps, octree, guidance, chunks, seed, report):
        seen["hunyuan3d_2mv"] = dict(views) | {"octree": octree, "guidance": guidance}
        report(0.5, "diffusion sampling")
        return sphere()

    monkeypatch.setattr(direct3d_s2, "generate", d3d)
    monkeypatch.setattr(hunyuan3d_2mv, "generate_multiview", hy)
    return seen


def side(w: int, h: int) -> Image.Image:
    a = np.zeros((64, 64), np.uint8)
    a[32 - h // 2 : 32 + h // 2, 32 - w // 2 : 32 + w // 2] = 255
    return Image.fromarray(np.dstack([np.full((64, 64, 3), 90, np.uint8), a]), "RGBA")


def test_auto_routes_by_view_count(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = views_fake(monkeypatch)
    r = generate(cutout(), lambda p, m: None, seed=1)
    assert r.meta["generator"] == "direct3d_s2" and r.meta["views_used"] == ["front"]
    assert seen["direct3d_s2"]["guidance"] == 7.0  # the model's default
    r = generate({"back": cutout(), "front": cutout()}, lambda p, m: None, seed=1)
    assert r.meta["generator"] == "hunyuan3d_2mv" and r.meta["views_used"] == ["front", "back"]
    assert r.meta["octree_resolution"] == 380 and "resolution" not in r.meta
    assert seen["hunyuan3d_2mv"]["guidance"] is None  # the pipeline's own default
    assert set(r.meta) >= {"generator", "views_used", "octree_resolution", "steps", "seed"}


def test_explicit_hunyuan_with_one_view(monkeypatch: pytest.MonkeyPatch) -> None:
    views_fake(monkeypatch)
    r = generate(cutout(), lambda p, m: None, generator="hunyuan3d_2mv", octree_resolution=256)
    assert r.meta["generator"] == "hunyuan3d_2mv" and r.meta["octree_resolution"] == 256


def test_direct3d_with_several_views_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    views_fake(monkeypatch)
    with pytest.raises(ValueError, match="Direct3D-S2 takes one image, got 2 views"):
        generate({"front": cutout(), "left": cutout()}, lambda p, m: None, generator="direct3d_s2")


@pytest.mark.parametrize(
    "views",
    [
        {"left": cutout()},  # no front
        {"front": cutout(), "back": Image.new("RGBA", (8, 8))},  # empty alpha in one view
        {"front": cutout(), "left": Image.new("RGB", (8, 8))},  # no alpha in one view
    ],
)
def test_rejects_bad_views(views: dict) -> None:
    with pytest.raises(ValueError):
        generate(views, lambda p, m: None)


def test_views_reach_the_model_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """No framing of our own: the pipeline recentres every view the same way."""
    seen = views_fake(monkeypatch)
    views = {"front": cutout(), "left": side(20, 40), "back": side(30, 40), "right": side(20, 40)}
    generate(views, lambda p, m: None)
    for name, img in views.items():
        assert seen["hunyuan3d_2mv"][name].tobytes() == img.tobytes()
        assert seen["hunyuan3d_2mv"][name].size == img.size


def test_view_warnings() -> None:
    ok = {"front": side(30, 40), "back": side(30, 40), "left": side(20, 40), "right": side(22, 40)}
    assert gen.view_warnings(ok) == []
    bad = ok | {"back": side(60, 20)}  # back much wider than front
    assert any("front and back" in w for w in gen.view_warnings(bad))
    ring = side(40, 40)
    a = np.asarray(ring).copy()
    a[16:48, 16:48, 3] = 0
    a[16:48, 12:16, 3] = 255
    a[16:48, 48:52, 3] = 255  # two thin bars: fills little of its bbox
    warn = gen.view_warnings(ok | {"left": Image.fromarray(a, "RGBA")})
    assert any(w.startswith("left: the object fills") for w in warn)


def test_one_generator_resident_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    views_fake(monkeypatch)
    unloaded: list[str] = []
    monkeypatch.setattr(direct3d_s2, "unload", lambda: unloaded.append("direct3d_s2"))
    monkeypatch.setattr(hunyuan3d_2mv, "unload", lambda: unloaded.append("hunyuan3d_2mv"))
    generate(cutout(), lambda p, m: None)
    generate({"front": cutout(), "back": cutout()}, lambda p, m: None)
    assert unloaded == ["hunyuan3d_2mv", "direct3d_s2"]
