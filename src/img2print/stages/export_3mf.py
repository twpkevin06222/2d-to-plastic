"""Stage 5: export the parts GLB for printing. CPU only.

- stl: the source mesh (part caps removed, parts rejoined), one closed body, binary STL.
- 3mf: 3MF core spec. One mesh object per part, coloured through `basematerials`, grouped by
  one components object that is the single build item. No Bambu metadata.
- bambu_3mf: not written yet. Bambu's part/filament metadata is not in the 3MF standard and
  must be derived from tests/fixtures/bambu_reference.3mf (CLAUDECODE.md), which is missing.

All formats: GLB metres +Y up -> millimetres +Z up (mesh/units.py); with plate_center, the
model is centred on X/Y = 0 with its lowest point at z = 0. Each output is parsed back and
checked (well-formed XML, vertex/triangle counts, every volume closed) before it is returned.
"""

import io
import re
import struct
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from numpy.typing import NDArray

from img2print.mesh.units import m_to_mm, yup_to_zup
from img2print.stages.parts import load_parts, part_nodes

Format = Literal["bambu_3mf", "3mf", "stl"]
CORE_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
NS = {"m": CORE_NS}
AMS_SLOTS = 4  # one AMS
MAX_FILAMENTS = 16  # four AMS units
HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


@dataclass
class ExportResult:
    data: bytes
    filename_ext: str
    warnings: list[str] = field(default_factory=list)
    meta: dict[str, object] = field(default_factory=dict)


def export(
    parts_glb: bytes,
    colors: dict[int, str] | None = None,
    filament_map: dict[int, int] | None = None,
    fmt: Format = "bambu_3mf",
    plate_center: bool = True,
) -> ExportResult:
    """colors overrides the parts GLB's node colours; filament_map (part -> 1-based filament
    slot) overrides the default of one slot per distinct colour."""
    parts = _parts_mm(parts_glb, plate_center)
    part_colors = {i: c for i, (_, c) in enumerate(parts)} | (colors or {})
    for c in part_colors.values():
        if not HEX.match(c):
            raise ValueError(f"colour must be #RRGGBB, got {c!r}")
    slots, slot_colors, warnings = filament_slots(
        {i: part_colors[i] for i in range(len(parts))}, filament_map
    )
    meshes = [m for m, _ in parts]
    meta: dict[str, object] = {
        "parts": len(parts),
        "filaments": len(slot_colors),
        "part_filament": slots,
        "filament_colors": slot_colors,
        "bbox_mm": _bbox([m.vertices for m in meshes]),
    }
    if fmt == "stl":
        mesh, _, _ = load_parts(parts_glb)
        v = yup_to_zup(m_to_mm(np.asarray(mesh.vertices)))
        if plate_center:
            v = v - _offset([v])
        data = _stl(v, np.asarray(mesh.faces))
        _check_stl(data, len(mesh.faces))
        return ExportResult(data, "stl", warnings, meta)
    if fmt == "3mf":
        data = _plain_3mf(meshes, [part_colors[i] for i in range(len(parts))])
        _check_3mf(data, meshes)
        return ExportResult(data, "3mf", warnings, meta)
    if fmt == "bambu_3mf":
        raise NotImplementedError(
            "bambu_3mf needs tests/fixtures/bambu_reference.3mf (a 2-colour file exported by "
            "Bambu Studio) to derive Bambu's metadata from; see docs/3mf-notes.md"
        )
    raise ValueError(f"unknown format {fmt!r}")


def filament_slots(
    colors: dict[int, str], filament_map: dict[int, int] | None = None
) -> tuple[dict[int, int], list[str], list[str]]:
    """Part -> 1-based filament slot, slot colours, warnings.

    Default: one slot per distinct colour (case-insensitive), numbered in part order, so parts
    with the same colour share a filament.
    """
    warnings: list[str] = []
    if filament_map is None:
        order: list[str] = []
        for i in sorted(colors):
            if colors[i].upper() not in order:
                order.append(colors[i].upper())
        slots = {i: order.index(colors[i].upper()) + 1 for i in colors}
        slot_colors = order
    else:
        if set(filament_map) != set(colors):
            raise ValueError("filament_map must give a slot for every part")
        if min(filament_map.values()) < 1:
            raise ValueError("filament slots are 1-based")
        slots = dict(filament_map)
        slot_colors = []
        for s in range(1, max(slots.values()) + 1):
            used = sorted({colors[i].upper() for i in colors if slots[i] == s})
            if len(used) > 1:
                warnings.append(f"filament {s} is given parts of colours {used}; using {used[0]}")
            slot_colors.append(used[0] if used else "#FFFFFF")  # an unused slot
    n = len(slot_colors)
    if n > MAX_FILAMENTS:
        warnings.append(f"{n} filaments: more than {MAX_FILAMENTS}, the most 4 AMS units hold")
    elif n > AMS_SLOTS:
        warnings.append(f"{n} filaments: more than one AMS ({AMS_SLOTS} slots) holds")
    return slots, slot_colors, warnings


def _parts_mm(glb: bytes, plate_center: bool) -> list[tuple[trimesh.Trimesh, str]]:
    """Each part (with its caps: a closed volume) in the print frame, and its colour."""
    nodes, _ = part_nodes(glb)
    if not nodes:
        raise ValueError("not a parts GLB: run the parts stage first")
    verts = [yup_to_zup(m_to_mm(np.asarray(m.vertices))) for m, _, _ in nodes]
    off = _offset(verts) if plate_center else np.zeros(3)
    return [
        (trimesh.Trimesh(v - off, m.faces, process=False), str(extras.get("color", "#FFFFFF")))
        for v, (m, _, extras) in zip(verts, nodes, strict=True)
    ]


def _offset(verts: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Translation that centres X/Y on 0 and puts the lowest point on z = 0."""
    v = np.vstack(verts)
    lo, hi = v.min(0), v.max(0)
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])


def _bbox(verts: Sequence[NDArray[np.float64]]) -> list[float]:
    v = np.vstack(verts)
    return [round(float(x), 3) for x in v.max(0) - v.min(0)]


# --- STL ----------------------------------------------------------------------------------


def _stl(v: NDArray[np.float64], f: NDArray[np.int64]) -> bytes:
    tri = v[f].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"], rec["v"] = n, tri
    header = b"img2print binary STL, millimetres, +Z up".ljust(80, b" ")
    return header + struct.pack("<I", len(f)) + rec.tobytes()


def _check_stl(data: bytes, faces: int) -> None:
    (n,) = struct.unpack_from("<I", data, 80)
    if n != faces or len(data) != 84 + 50 * n:
        raise RuntimeError(f"STL check: header says {n} triangles, expected {faces}")
    mesh = trimesh.load(io.BytesIO(data), file_type="stl")  # merges the per-triangle vertices
    if not mesh.is_watertight:
        raise RuntimeError("STL check: the exported mesh is not closed")


# --- 3MF core -----------------------------------------------------------------------------

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>"""
RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>"""  # noqa: E501


def _mesh_xml(m: trimesh.Trimesh) -> str:
    verts = "".join(f'<vertex x="{x:.5f}" y="{y:.5f}" z="{z:.5f}"/>' for x, y, z in m.vertices)
    tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces)
    return f"<mesh><vertices>{verts}</vertices><triangles>{tris}</triangles></mesh>"


def _plain_3mf(meshes: Sequence[trimesh.Trimesh], colors: Sequence[str]) -> bytes:
    """Materials are id 1; part i is object i + 2; the assembly, the one build item, is last."""
    bases = "".join(
        f'<base name="part_{i:03d}" displaycolor="{c.upper()}FF"/>' for i, c in enumerate(colors)
    )
    objs = "".join(
        f'<object id="{i + 2}" name="part_{i:03d}" type="model" pid="1" pindex="{i}">'
        f"{_mesh_xml(m)}</object>"
        for i, m in enumerate(meshes)
    )
    asm = len(meshes) + 2
    comps = "".join(f'<component objectid="{i + 2}"/>' for i in range(len(meshes)))
    model = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
        f'xmlns="{CORE_NS}"><resources><basematerials id="1">{bases}</basematerials>{objs}'
        f'<object id="{asm}" name="model" type="model"><components>{comps}</components>'
        f'</object></resources><build><item objectid="{asm}"/></build></model>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("3D/3dmodel.model", model)
    return buf.getvalue()


def _check_3mf(data: bytes, meshes: Sequence[trimesh.Trimesh]) -> None:
    """Parse back: package parts present, XML well formed, counts match, every object closed."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        for need in ("[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model"):
            if need not in names:
                raise RuntimeError(f"3MF check: {need} missing")
        for name in ("[Content_Types].xml", "_rels/.rels"):
            ET.fromstring(z.read(name))
        root = ET.fromstring(z.read("3D/3dmodel.model"))
    if root.get("unit") != "millimeter":
        raise RuntimeError("3MF check: unit is not millimeter")
    objs = mesh_objects(root)
    if len(objs) != len(meshes):
        raise RuntimeError(f"3MF check: {len(objs)} mesh objects, expected {len(meshes)}")
    for o, m in zip(objs, meshes, strict=True):
        v, f = object_mesh(o)
        if v.shape != m.vertices.shape or f.shape != m.faces.shape:
            raise RuntimeError(f"3MF check: object {o.get('id')} counts differ")
        if not trimesh.Trimesh(v, f, process=False).is_watertight:
            raise RuntimeError(f"3MF check: object {o.get('id')} is not closed")


def mesh_objects(root: ET.Element) -> list[ET.Element]:
    """The <object>s of a 3MF model that carry a mesh (not components)."""
    objs = root.iterfind("m:resources/m:object", NS)
    return [o for o in objs if o.find("m:mesh", NS) is not None]


def object_mesh(obj: ET.Element) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    v = [[float(e.get(a, "nan")) for a in "xyz"] for e in obj.iterfind(".//m:vertex", NS)]
    tri = obj.iterfind(".//m:triangle", NS)
    f = [[int(e.get(a, "-1")) for a in ("v1", "v2", "v3")] for e in tri]
    return np.array(v, np.float64), np.array(f, np.int64)
