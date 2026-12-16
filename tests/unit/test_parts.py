import json

import numpy as np
import pytest
import trimesh

from img2print.adapters import p3sam, partfield
from img2print.mesh.io import glb_json
from img2print.stages import parts as P


def two_boxes() -> tuple[trimesh.Trimesh, np.ndarray]:
    """A closed 2 x 1 x 1 box with a vertex ring at x = 0, labelled by side."""
    m = trimesh.creation.box((2.0, 1.0, 1.0)).subdivide().subdivide()
    return m, (m.triangles_center[:, 0] > 0).astype(np.int64)


def mesh_glb(m: trimesh.Trimesh) -> bytes:
    return m.export(file_type="glb")


def test_split_and_cap_two_boxes() -> None:
    m, labels = two_boxes()
    r = P.build(m, labels, {})
    assert r.meta["n_parts"] == 2 and r.meta["all_watertight"] and r.meta["all_volumes"]
    assert r.meta["auto_merged"] == [] and r.meta["thin_parts"] == []
    json.dumps(r.parts)  # plain Python types only
    nodes = [n["name"] for n in glb_json(r.glb)["nodes"] if n["name"].startswith("part_")]
    assert nodes == ["part_000", "part_001"]
    scene = trimesh.load(__import__("io").BytesIO(r.glb), file_type="glb", process=False)
    for name in nodes:
        part = scene.geometry[scene.graph[name][1]]
        assert part.is_watertight and part.is_volume
        assert part.volume == pytest.approx(1.0, rel=1e-6)  # each half is a closed unit cube
    assert all(p["cap_faces"] > 0 for p in r.parts)
    assert sum(p["faces"] for p in r.parts) == len(m.faces)
    extras = {n["name"]: n["extras"] for n in glb_json(r.glb)["nodes"] if "extras" in n}
    assert extras["part_000"]["color"] != extras["part_001"]["color"]


def test_parts_glb_round_trips_to_source_mesh_and_labels() -> None:
    m, labels = two_boxes()
    r = P.build(m, labels, {})
    mesh, back, colors = P.load_parts(r.glb)
    assert mesh.is_watertight and len(mesh.faces) == len(m.faces)
    assert np.bincount(back).tolist() == np.bincount(labels).tolist()
    assert colors == {p["id"]: p["color"] for p in r.parts}


def test_merge_parts() -> None:
    m, labels = two_boxes()
    r = P.merge_parts(P.build(m, labels, {}).glb, [0, 1])
    assert r.meta["n_parts"] == 1 and r.parts[0]["cap_faces"] == 0
    assert r.parts[0]["watertight"] and r.parts[0]["faces"] == len(m.faces)
    with pytest.raises(ValueError):
        P.merge_parts(P.build(m, labels, {}).glb, [0, 5])


def test_reassign_moves_faces_by_glb_index() -> None:
    m, labels = two_boxes()
    built = P.build(m, labels, {})
    mesh, back, _ = P.load_parts(built.glb)
    # a brush stroke along the cut: part 1's band 0 < x < 0.5 joins part 0
    band = np.flatnonzero((back == 1) & (mesh.triangles_center[:, 0] < 0.5))
    # GLB face ids of part_001 start after all of part_000's faces (its caps included)
    first = built.parts[0]
    offset = first["faces"] + first["cap_faces"]
    r = P.reassign(built.glb, (offset + band - int((back == 0).sum())).tolist(), 0)
    assert [p["faces"] for p in r.parts] == [96 + len(band), 96 - len(band)]
    assert r.meta["all_watertight"]
    assert r.parts[0]["bbox_m"]["max"][0] == pytest.approx(0.5)  # the cut moved to x = 0.5


def test_auto_with_mocked_p3sam(monkeypatch: pytest.MonkeyPatch) -> None:
    m, labels = two_boxes()
    noisy = labels.copy()
    noisy[3] = 9  # single-face speck, cleaned up
    noisy[5] = -1
    monkeypatch.setattr(p3sam, "auto", lambda mesh, seed: noisy)
    r = P.segment_parts(mesh_glb(m), "auto", seed=1, report=lambda p, s: None, min_part_faces=5)
    assert r.meta["n_parts"] == 2 and r.meta["model"] == "p3sam" and r.meta["seed"] == 1
    assert r.meta["raw_parts"] == 3 and r.meta["all_watertight"]


def test_auto_with_n_parts_uses_partfield(monkeypatch: pytest.MonkeyPatch) -> None:
    m, labels = two_boxes()
    monkeypatch.setattr(partfield, "cluster", lambda mesh, n: labels)
    r = P.segment_parts(mesh_glb(m), "auto", n_parts=2, report=lambda p, s: None, min_part_faces=5)
    assert r.meta["model"] == "partfield" and r.meta["n_parts"] == 2


def test_click_carves_a_new_part(monkeypatch: pytest.MonkeyPatch) -> None:
    m, labels = two_boxes()

    def corner_of(mesh: trimesh.Trimesh) -> np.ndarray:
        return (mesh.triangles_center[:, 0] > 0.5) & (mesh.triangles_center[:, 1] > 0)

    corner = corner_of(m)
    seen = {}

    def fake(mesh, clicks, seed, granularity):  # mesh rebuilt from the parts GLB: own face order
        seen["clicks"], seen["granularity"] = clicks, granularity
        return [corner_of(mesh)], [[{"share": 0.1, "iou": 0.9}] * 3]

    monkeypatch.setattr(p3sam, "points", fake)
    base = P.build(m, labels, {})
    r = P.segment_parts(
        base.glb,
        "click",
        points=[[0.9, 0.4, 0.0]],
        report=lambda p, s: None,
        min_part_faces=5,
        smooth_iterations=0,  # exact face counts
        granularity="medium",
    )
    assert seen["clicks"].shape == (1, 3) and seen["granularity"] == "medium"
    assert len(r.meta["click_candidates"][0]) == 3
    assert r.meta["n_parts"] == 3 and r.meta["all_watertight"]
    assert sorted(p["faces"] for p in r.parts) == sorted(
        [int((labels == 0).sum()), int((labels == 1).sum() - corner.sum()), int(corner.sum())]
    )
    # the existing parts keep their colours
    assert {p["color"] for p in base.parts} <= {p["color"] for p in r.parts}


def cup() -> tuple[trimesh.Trimesh, np.ndarray]:
    """An open-top box cup (2 x 2 x 2, walls 0.2); label 1 = its inner surface."""
    import manifold3d as m3

    outer = m3.Manifold.cube((2, 2, 2), center=True)
    hole = m3.Manifold.cube((1.6, 1.6, 2), center=True).translate((0, 0, 0.2 + 0.001))
    out = (outer - hole).to_mesh()
    m = trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], out.tri_verts)
    c = m.triangles_center
    inner = (
        (np.abs(c[:, 0]) < 0.81) & (np.abs(c[:, 1]) < 0.81) & (c[:, 2] > -0.81) & (c[:, 2] < 0.99)
    )
    return m, inner.astype(np.int64)


def test_inside_out_part_is_merged_into_its_neighbour() -> None:
    m, labels = cup()
    assert m.is_volume and 0 < labels.sum() < len(labels)
    r = P.build(m, labels, {})
    assert r.meta["n_parts"] == 1 and r.meta["all_volumes"]
    assert r.meta["auto_merged"] == [{"faces": int(labels.sum()), "reason": "inside_out"}]
    assert r.parts[0]["volume_m3"] == pytest.approx(m.volume, rel=1e-6)


def test_thin_part_is_flagged() -> None:
    m = trimesh.creation.icosphere(subdivisions=5, radius=0.05)  # 5 cm sphere, GLB metres
    patch = (m.triangles_center[:, 2] > 0.049).astype(np.int64)  # a 1 mm-high spherical cap
    r = P.build(m, patch, {})  # closes into a lens about 0.5 mm thick on average
    thin = [p for p in r.parts if p["thin"]]
    assert len(thin) == 1 and thin[0]["faces"] == int(patch.sum())
    assert r.meta["thin_parts"] == [thin[0]["id"]] and r.meta["all_volumes"]


def test_flat_patch_closes_to_nothing_and_is_merged() -> None:
    m = trimesh.creation.box((0.1, 0.1, 0.1)).subdivide().subdivide()
    c = m.triangles_center
    patch = ((c[:, 2] > 0.049) & (np.abs(c[:, 0]) < 0.03) & (np.abs(c[:, 1]) < 0.03)).astype(
        np.int64
    )
    r = P.build(m, patch, {})
    assert r.meta["n_parts"] == 1 and r.meta["auto_merged"][0]["faces"] == int(patch.sum())
