import io
import json
import struct
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import trimesh

from img2print.stages import parts as P
from img2print.stages.export_3mf import (
    NS,
    export,
    filament_slots,
    mesh_objects,
    object_mesh,
)


def two_part_glb(colors: dict[int, str] | None = None) -> bytes:
    """A 20 x 10 x 10 mm bar (GLB metres, +Y up) split into two closed 10 mm cubes."""
    m = trimesh.creation.box((0.02, 0.01, 0.01)).subdivide().subdivide()
    m.apply_translation([0.5, 0.3, -0.2])  # off-centre and off the plate
    labels = (m.triangles_center[:, 0] > 0.5).astype(np.int64)
    return P.build(m, labels, colors or {}).glb


def model_xml(data: bytes) -> ET.Element:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return ET.fromstring(z.read("3D/3dmodel.model"))


def all_vertices(data: bytes) -> list[np.ndarray]:
    return [object_mesh(o)[0] for o in mesh_objects(model_xml(data))]


def test_plain_3mf_round_trip() -> None:
    r = export(two_part_glb({0: "#ff0000", 1: "#00FF00"}), fmt="3mf")
    root = model_xml(r.data)
    assert root.get("unit") == "millimeter"
    bases = root.findall("m:resources/m:basematerials/m:base", NS)
    assert [b.get("displaycolor") for b in bases] == ["#FF0000FF", "#00FF00FF"]
    objs = mesh_objects(root)
    assert [o.get("pindex") for o in objs] == ["0", "1"] and all(o.get("pid") == "1" for o in objs)
    for o in objs:  # each part is a closed 10 mm cube
        mesh = trimesh.Trimesh(*object_mesh(o))
        assert mesh.is_watertight and mesh.volume == pytest.approx(1000, rel=1e-4)
    assert len(root.findall("m:build/m:item", NS)) == 1  # one object: the assembly
    scene = trimesh.load(io.BytesIO(r.data), file_type="3mf")  # an independent reader
    assert len(scene.geometry) == 2


def test_units_axes_and_plate() -> None:
    r = export(two_part_glb(), fmt="3mf")
    v = np.vstack(all_vertices(r.data))
    lo, hi = v.min(0), v.max(0)
    assert hi - lo == pytest.approx([20, 10, 10], abs=1e-3)  # a 10 mm cube is 10 mm
    assert lo[2] == pytest.approx(0, abs=1e-4)  # on the plate
    assert (lo[:2] + hi[:2]) / 2 == pytest.approx([0, 0], abs=1e-4)  # centred
    assert r.meta["bbox_mm"] == pytest.approx([20, 10, 10], abs=1e-3)
    raw = np.vstack(all_vertices(export(two_part_glb(), fmt="3mf", plate_center=False).data))
    # GLB (x, y, z) m -> (1000 x, -1000 z, 1000 y) mm; the bar's centre is (0.5, 0.3, -0.2) m
    assert raw.mean(0) == pytest.approx([500, 200, 300], abs=0.5)


def test_tall_object_stands_up() -> None:
    m = trimesh.creation.box((0.01, 0.03, 0.01))  # 30 mm tall along glTF +Y
    r = export(P.build(m, np.zeros(len(m.faces), np.int64), {}).glb, fmt="stl")
    assert r.meta["bbox_mm"] == pytest.approx([10, 10, 30], abs=1e-3)


def test_stl_round_trip() -> None:
    glb = two_part_glb()
    r = export(glb, fmt="stl")
    (n,) = struct.unpack_from("<I", r.data, 80)
    source, _, _ = P.load_parts(glb)
    assert n == len(source.faces) and len(r.data) == 84 + 50 * n  # caps dropped: one body
    mesh = trimesh.load(io.BytesIO(r.data), file_type="stl")
    assert mesh.is_watertight and mesh.volume == pytest.approx(2000, rel=1e-4)
    assert mesh.bounds[0][2] == pytest.approx(0, abs=1e-4)


def bambu_files(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return {n: z.read(n) for n in z.namelist()}


def test_bambu_round_trip() -> None:
    glb = two_part_glb({0: "#ff0000", 1: "#00ff00"})
    r = export(glb, fmt="bambu_3mf")
    files = bambu_files(r.data)
    root = ET.fromstring(files["3D/3dmodel.model"])
    item = root.find("m:build/m:item", NS)
    assert item is not None and item.get("transform") == "1 0 0 0 1 0 0 0 1 170.0 160.0 0"
    parts = mesh_objects(ET.fromstring(files["3D/Objects/object_1.model"]))
    assert len(parts) == 2
    for o in parts:
        mesh = trimesh.Trimesh(*object_mesh(o))
        assert mesh.is_watertight and mesh.volume == pytest.approx(1000, rel=1e-4)
    v = np.vstack([object_mesh(o)[0] for o in parts])
    assert v.max(0) - v.min(0) == pytest.approx([20, 10, 10], abs=1e-3)
    assert v.min(0)[2] == pytest.approx(0, abs=1e-4)
    cfg = ET.fromstring(files["Metadata/model_settings.config"])
    extruders = [e.get("value") for e in cfg.iterfind("object/part/metadata[@key='extruder']")]
    assert extruders == ["1", "2"]
    project = json.loads(files["Metadata/project_settings.config"])
    assert project["filament_colour"] == ["#FF0000", "#00FF00"]


def test_bambu_shared_colour_shares_a_filament() -> None:
    r = export(two_part_glb(), {0: "#123456", 1: "#123456"}, fmt="bambu_3mf")
    files = bambu_files(r.data)
    cfg = ET.fromstring(files["Metadata/model_settings.config"])
    extruders = [e.get("value") for e in cfg.iterfind("object/part/metadata[@key='extruder']")]
    assert extruders == ["1", "1"]
    assert json.loads(files["Metadata/project_settings.config"])["filament_colour"] == ["#123456"]


def test_bambu_matches_the_reference_layout() -> None:
    """The keys the writer relies on are where Bambu Studio put them in its own file."""
    ref = bambu_files((Path(__file__).parents[1] / "fixtures" / "bambu_reference.3mf").read_bytes())
    ours = bambu_files(export(two_part_glb(), fmt="bambu_3mf").data)
    shared = ("3D/3dmodel.model", "3D/_rels/3dmodel.model.rels", "Metadata/model_settings.config")
    for name in shared:
        assert name in ref and name in ours
    for files in (ref, ours):
        cfg = ET.fromstring(files["Metadata/model_settings.config"])
        assert cfg.findall("object/part/metadata[@key='extruder']")
        assert "filament_colour" in json.loads(files["Metadata/project_settings.config"])
        root = ET.fromstring(files["3D/3dmodel.model"])
        assert root.get("unit") == "millimeter"
        assert root.findall("m:resources/m:object/m:components/m:component", NS)


def test_slot_dedup() -> None:
    slots, cols, warns = filament_slots({0: "#ff0000", 1: "#00ff00", 2: "#FF0000", 3: "#0000ff"})
    assert slots == {0: 1, 1: 2, 2: 1, 3: 3} and cols == ["#FF0000", "#00FF00", "#0000FF"]
    assert warns == []
    slots, cols, warns = filament_slots({0: "#ff0000", 1: "#00ff00"}, {0: 2, 1: 2})
    assert slots == {0: 2, 1: 2} and len(cols) == 2 and any("filament 2" in w for w in warns)
    with pytest.raises(ValueError):
        filament_slots({0: "#ff0000", 1: "#00ff00"}, {0: 1})


@pytest.mark.parametrize(
    ("n", "expect"), [(4, None), (5, "more than one AMS"), (17, "more than 16")]
)
def test_filament_count_warnings(n: int, expect: str | None) -> None:
    _, _, warns = filament_slots({i: f"#{i:06X}" for i in range(n)})
    assert (warns == []) if expect is None else any(expect in w for w in warns)


def test_export_rejects_bad_colour() -> None:
    with pytest.raises(ValueError):
        export(two_part_glb(), {0: "red"}, fmt="3mf")
    with pytest.raises(ValueError, match="no part"):
        export(two_part_glb(), {5: "#FF0000"}, fmt="3mf")
