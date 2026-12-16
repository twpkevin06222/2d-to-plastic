"""Stage 4: split the print mesh into colourable parts.

The parts GLB is the state the UI round-trips: nodes `part_000`, `part_001`, ... one per part,
each closed on its own (cap faces added along the cuts) so each can be its own 3MF volume.
Node extras hold the part's colour and its cap faces, which is enough to rebuild the original
mesh and its per-face labels; so merge_parts and reassign need only that GLB.

segment_parts runs a model and needs the GPU lock (held by the caller, as for every stage);
merge_parts and reassign are CPU only.
"""

import io
import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import trimesh
from numpy.typing import NDArray

from img2print.adapters import p3sam, partfield
from img2print.mesh.io import glb_json, with_node_extras
from img2print.mesh.labels import (
    compact,
    face_neighbours,
    merge_small_regions,
    smooth_labels,
)
from img2print.mesh.repair import close_holes

# Tableau 10, a qualitative palette; cycled past 10 parts.
PALETTE = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
           "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC"]  # fmt: skip
Report = Callable[[float, str], None]
# A part whose volume / surface area is under this is a thin shell (a decal or grille patch
# closed across its own boundary); it is kept but flagged. GLB metres.
THIN_M = 0.001


@dataclass
class PartsResult:
    glb: bytes  # nodes part_000..., metres, +Y up
    parts: list[dict[str, Any]]
    labels: list[int]  # per face of the source mesh, for a later per-triangle paint export
    meta: dict[str, Any]


def segment_parts(
    glb: bytes,
    mode: Literal["auto", "click"],
    *,
    points: Sequence[Sequence[float]] | None = None,
    labels: Sequence[int] | None = None,
    n_parts: int | None = None,
    seed: int | None = None,
    report: Report,
    granularity: p3sam.Granularity | None = None,
    min_part_faces: int = 500,
    smooth_iterations: int = 3,
) -> PartsResult:
    """auto: P3-SAM picks the parts; with n_parts, PartField clusters into that many.
    click: each point's P3-SAM part becomes a new part, carved out of the existing labelling
    (`labels`, else the parts in `glb` if it is a parts GLB, else one part). P3-SAM offers
    three nested masks per point; `granularity` picks one by size (default: its best guess),
    and meta["click_candidates"] lists all three so the UI can offer smaller / larger."""
    t0 = time.perf_counter()
    seed = secrets.randbelow(2**31) if seed is None else seed
    report(0.0, "loading")
    mesh, current, colors = load_parts(glb)
    if labels is not None:
        if len(labels) != len(mesh.faces):
            raise ValueError(f"labels has {len(labels)} entries for {len(mesh.faces)} faces")
        current, colors = np.asarray(labels, np.int64), {}
    if current is None:
        current = np.zeros(len(mesh.faces), np.int64)  # one part

    if mode == "auto":
        if n_parts is not None:
            report(0.1, f"PartField: clustering into {n_parts} parts")
            raw, model = partfield.cluster(mesh, n_parts), "partfield"
        else:
            report(0.1, "P3-SAM: finding parts")
            raw, model = p3sam.auto(mesh, seed), "p3sam"
        colors = {}
    elif mode == "click":
        if not points:
            raise ValueError("click mode needs at least one point")
        clicks = np.asarray(points, np.float64).reshape(-1, 3)
        report(0.1, f"P3-SAM: parts under {len(clicks)} point(s)")
        raw, model = current.copy(), "p3sam"
        masks, candidates = p3sam.points(mesh, clicks, seed, granularity)
        for mask in masks:
            raw[mask] = raw.max() + 1  # a new part, carved out of whatever it was in
    else:
        raise ValueError(f"mode must be 'auto' or 'click', got {mode!r}")

    report(0.6, "cleaning labels")
    adjacency = np.asarray(mesh.face_adjacency, np.int64)
    clean = merge_small_regions(raw, adjacency, min_part_faces)
    clean = smooth_labels(clean, face_neighbours(adjacency, len(clean)), smooth_iterations)
    clean = merge_small_regions(clean, adjacency, min_part_faces)  # smoothing can split regions
    result = build(mesh, clean, colors, report)
    if mode == "click":
        result.meta["click_candidates"] = candidates
    result.meta |= {
        "mode": mode,
        "model": model,
        "seed": seed,
        "raw_parts": len(np.unique(raw[raw >= 0])),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return result


def merge_parts(glb: bytes, part_ids: Sequence[int]) -> PartsResult:
    """Merge the given parts into the first one."""
    mesh, labels, colors = load_parts(glb)
    if labels is None:
        raise ValueError("not a parts GLB")
    if len(part_ids) < 2 or not set(part_ids) <= set(labels.tolist()):
        raise ValueError(f"need two or more existing part ids, got {list(part_ids)}")
    labels[np.isin(labels, part_ids)] = part_ids[0]
    return build(mesh, labels, colors)


def reassign(glb: bytes, face_ids: Sequence[int], part_id: int) -> PartsResult:
    """Move faces to part `part_id` (an existing id, or the next free one for a new part).

    face_ids index the GLB's faces in node order (node offset + face index within the node),
    as a viewer's raycast reports them; cap faces are ignored (they are rebuilt).
    """
    mesh, labels, colors = load_parts(glb)
    if labels is None:
        raise ValueError("not a parts GLB")
    if not 0 <= part_id <= labels.max() + 1:
        raise ValueError(f"part_id must be 0..{labels.max() + 1}")
    _, glb_to_source = part_nodes(glb)
    ids = np.asarray(face_ids, np.int64)
    if ids.size and not (ids.min() >= 0 and ids.max() < len(glb_to_source)):
        raise ValueError(f"face ids must be 0..{len(glb_to_source) - 1}")
    src = glb_to_source[ids]
    labels[src[src >= 0]] = part_id
    return build(mesh, labels, colors)


def load_parts(glb: bytes) -> tuple[trimesh.Trimesh, NDArray[np.int64] | None, dict[int, str]]:
    """The source mesh, plus per-face labels and colours if `glb` is a parts GLB."""
    nodes, _ = part_nodes(glb)
    if not nodes:
        mesh = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")
        return trimesh.Trimesh(mesh.vertices, mesh.faces, process=False), None, {}
    meshes, labels, colors = [], [], {}
    for i, (part, caps, extras) in enumerate(nodes):
        keep = np.ones(len(part.faces), bool)
        keep[caps] = False
        meshes.append(trimesh.Trimesh(part.vertices, part.faces[keep], process=False))
        labels.append(np.full(int(keep.sum()), i, np.int64))
        colors[i] = extras.get("color", PALETTE[i % len(PALETTE)])
    mesh = trimesh.util.concatenate(meshes)
    mesh.merge_vertices()  # parts share their cut vertices exactly: this rejoins them
    return mesh, np.concatenate(labels), colors


def build(
    mesh: trimesh.Trimesh,
    labels: NDArray[np.int64],
    colors: dict[int, str],
    report: Report | None = None,
) -> PartsResult:
    """Split into closed parts; merge any part that does not close into a valid volume into
    its largest neighbour, and split again, until all are valid or cannot merge further.

    Invalid parts are surfaces that only close inside out (a mug's inner wall closed at its
    rim is the cavity, negative volume) or not at all; a 3MF volume must be a solid. Applies
    to merge_parts and reassign too, so an edit can be partly undone: meta["auto_merged"]
    says so.
    """
    adjacency = np.asarray(mesh.face_adjacency, np.int64)
    merged: list[dict[str, Any]] = []
    while True:
        result = _split(mesh, labels, colors, report)
        labels = np.asarray(result.labels, np.int64)
        colors = {p["id"]: p["color"] for p in result.parts}
        # one merge per pass, smallest invalid part first: two invalid neighbours could
        # otherwise swap into each other forever
        moves = [
            (p, _largest_neighbour(labels, adjacency, p["id"]))
            for p in sorted(result.parts, key=lambda p: p["faces"])
            if not p["valid_volume"]
        ]
        move = next(((p, j) for p, j in moves if j is not None), None)
        if move is None:
            break
        part, into = move
        labels[labels == part["id"]] = into
        reason = "inside_out" if part["watertight"] else "not_watertight"
        merged.append({"faces": part["faces"], "reason": reason})
    result.meta["auto_merged"] = merged
    return result


def _largest_neighbour(
    labels: NDArray[np.int64], adjacency: NDArray[np.int64], i: int
) -> int | None:
    a, b = labels[adjacency[:, 0]], labels[adjacency[:, 1]]
    nb = np.concatenate([b[(a == i) & (b != i)], a[(b == i) & (a != i)]])
    if len(nb) == 0:
        return None
    nb = np.unique(nb)
    return int(nb[np.argmax(np.bincount(labels)[nb])])


def _split(
    mesh: trimesh.Trimesh,
    labels: NDArray[np.int64],
    colors: dict[int, str],
    report: Report | None,
) -> PartsResult:
    """Compact labels, split into closed parts, write the parts GLB and the part table."""
    labels, mapping = compact(labels)
    colors = {mapping[o]: c for o, c in colors.items() if o in mapping}
    free = iter(c for c in PALETTE * 10 if c not in colors.values())
    scene, extras = trimesh.Scene(), {}
    parts: list[dict[str, Any]] = []
    n = int(labels.max()) + 1
    for i in range(n):
        if report:
            report(0.7 + 0.3 * i / n, f"closing part {i + 1}/{n}")
        sub = mesh.submesh([np.flatnonzero(labels == i)], append=True)
        v, f, caps = close_holes(np.asarray(sub.vertices), np.asarray(sub.faces))
        part = trimesh.Trimesh(v, f, process=False)
        name, color = f"part_{i:03d}", colors.get(i) or next(free, PALETTE[i % len(PALETTE)])
        scene.add_geometry(part, node_name=name, geom_name=name)
        extras[name] = {"part_id": i, "color": color, "cap_faces": np.flatnonzero(caps).tolist()}
        lo, hi = part.bounds
        volume = float(part.volume) if part.is_watertight else None
        valid = bool(part.is_volume) and (volume or 0) > 0
        parts.append({
            "id": i,
            "name": name,
            "color": color,
            "faces": int((~caps).sum()),
            "cap_faces": int(caps.sum()),
            "area_m2": float(sub.area),
            "bbox_m": {"min": lo.tolist(), "max": hi.tolist()},
            "watertight": bool(part.is_watertight),
            "is_volume": bool(part.is_volume),
            "volume_m3": volume,
            "valid_volume": valid,
            "thin": bool(valid and (volume or 0) / sub.area < THIN_M),
        })  # fmt: skip
    if report:
        report(1.0, "done")
    glb = with_node_extras(scene.export(file_type="glb"), extras)
    meta = {
        "n_parts": n,
        "all_watertight": all(p["watertight"] for p in parts),
        # A closed part can still be inside out (an inner surface, such as a mug's inner wall,
        # capped at its rim), which a 3MF volume cannot be.
        "all_volumes": all(p["valid_volume"] for p in parts),
        "thin_parts": [p["id"] for p in parts if p["thin"]],
    }
    return PartsResult(glb, parts, labels.tolist(), meta)


def part_nodes(
    glb: bytes,
) -> tuple[list[tuple[trimesh.Trimesh, list[int], dict[str, Any]]], NDArray[np.int64]]:
    """Part nodes in order as (mesh, cap faces, extras), and a map from GLB face index (node
    order) to source-mesh face index (-1 for caps). Empty for a plain mesh GLB."""
    doc = glb_json(glb)
    named = {n.get("name"): n.get("extras", {}) for n in doc.get("nodes", [])}
    names = sorted(k for k, e in named.items() if k and k.startswith("part_") and "cap_faces" in e)
    if not names:
        return [], np.zeros(0, np.int64)
    scene = trimesh.load(io.BytesIO(glb), file_type="glb", process=False)
    nodes, mapping, next_src = [], [], 0
    for name in names:
        transform, geom = scene.graph[name]
        part = scene.geometry[geom].copy()
        part.apply_transform(transform)
        caps = named[name]["cap_faces"]
        m = np.full(len(part.faces), -1, np.int64)
        keep = np.ones(len(part.faces), bool)
        keep[caps] = False
        m[keep] = np.arange(next_src, next_src + int(keep.sum()))
        next_src += int(keep.sum())
        mapping.append(m)
        nodes.append((part, caps, named[name]))
    return nodes, np.concatenate(mapping)
