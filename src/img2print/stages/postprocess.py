"""Stage 3: repair, decimate, orient, flat base, scale to mm, printability report. CPU only.

Works in the print frame (+Z up, mm) from step 7 on; the output GLB goes back to the
interchange frame (metres, +Y up) at real size, so only export needs to convert again.
"""

import io
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import manifold3d
import numpy as np
import pymeshlab
import trimesh
from numpy.typing import NDArray

from img2print.config import get_settings
from img2print.mesh.repair import decimate
from img2print.mesh.units import mm_to_m, yup_to_zup, zup_to_yup

Axis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0)}
AXES |= {"+z": (0, 0, 1), "-z": (0, 0, -1)}
DEFAULT_HEIGHT_MM = 100.0
THIN_SAMPLES = 4000
OVERHANG_DEG = 45.0
BED_MM = 0.2  # faces this close to the plate rest on it, so they are not overhangs


@dataclass
class PostprocessOptions:
    target_height_mm: float | None = None  # default DEFAULT_HEIGHT_MM if neither is given
    target_longest_mm: float | None = None
    target_faces: int | None = None  # default settings.print_target_faces
    min_component_ratio: float = 0.01  # of the largest component's volume
    fill_holes: bool = True
    base_cut_mm: float = 0.0
    up_axis: Axis = "+y"  # of the input GLB
    nozzle_mm: float = 0.4
    hollow: bool = False
    wall_mm: float = 2.0
    smooth_iterations: int = 0

    def __post_init__(self) -> None:
        if self.target_height_mm is not None and self.target_longest_mm is not None:
            raise ValueError("give target_height_mm or target_longest_mm, not both")
        if self.target_height_mm is None and self.target_longest_mm is None:
            self.target_height_mm = DEFAULT_HEIGHT_MM
        if (self.target_height_mm or self.target_longest_mm or 0) <= 0:
            raise ValueError("target size must be > 0 mm")
        if self.up_axis not in AXES:
            raise ValueError(f"up_axis must be one of {list(AXES)}")
        if self.base_cut_mm < 0 or self.nozzle_mm <= 0 or self.smooth_iterations < 0:
            raise ValueError("base_cut_mm, nozzle_mm and smooth_iterations must be >= 0")


@dataclass
class PostprocessResult:
    glb: bytes  # metres, +Y up, real size
    report: dict[str, Any]


def postprocess(
    glb: bytes, opts: PostprocessOptions, report: Callable[[float, str], None]
) -> PostprocessResult:
    flags: list[str] = []
    report(0.0, "loading")
    mesh = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")  # merges all nodes
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)  # geometry only
    faces_before = len(mesh.faces)
    if faces_before == 0:
        raise ValueError("the GLB has no triangles")

    report(0.05, "cleaning")
    mesh = clean(mesh)
    report(0.15, "removing floating pieces")
    mesh, removed = drop_small_components(mesh, opts.min_component_ratio)
    report(0.25, "filling holes")
    mesh, how = make_watertight(mesh, opts.fill_holes)
    if how is None:
        flags.append("not_watertight_after_repair")
    if opts.smooth_iterations:
        report(0.35, "smoothing")
        trimesh.smoothing.filter_taubin(mesh, iterations=opts.smooth_iterations)
    target = opts.target_faces or get_settings().print_target_faces
    if len(mesh.faces) > target:
        report(0.45, f"decimating to {target:,} faces")
        v, f = decimate(mesh.vertices, mesh.faces, target)
        mesh, _ = make_watertight(trimesh.Trimesh(v, f, process=False), fill_holes=False)

    report(0.6, "orienting and scaling")
    mesh.vertices = orient(mesh.vertices, opts.up_axis)
    mesh, scale, cut_mm = cut_and_scale(mesh, opts, flags)
    if opts.hollow:
        # TODO: hollowing. manifold3d has no offset; minkowski_difference with a sphere on a
        # 300k-face mesh is too slow and the result unreliable. FDM slicers infill anyway.
        flags.append("hollow_skipped")

    report(0.75, "printability report")
    thin_frac, thin_faces = thin_walls(mesh, 2 * opts.nozzle_mm)
    if thin_frac > 0:
        flags.append("thin_walls")
    out = trimesh.Trimesh(zup_to_yup(mm_to_m(mesh.vertices)), mesh.faces, process=False)
    lo, hi = mesh.bounds
    rep = {
        "watertight": bool(mesh.is_watertight),
        "is_volume": bool(mesh.is_volume),
        "n_bodies": int(mesh.body_count),
        "bbox_mm": [round(float(x), 2) for x in hi - lo],
        "volume_cm3": round(float(mesh.volume) / 1000, 2) if mesh.is_watertight else None,
        "faces_before": faces_before,
        "faces_after": len(mesh.faces),
        "components_removed": removed,
        "repair": how,
        "base_cut_mm": round(cut_mm, 3),
        "thin_wall": {
            "threshold_mm": 2 * opts.nozzle_mm,
            "fraction": round(thin_frac, 4),
            "face_indices": thin_faces,  # into the output GLB's faces
        },
        "overhang_fraction": round(overhang_fraction(mesh), 4),
        "mm_per_input_unit": scale,
        "glb_units": "m, +Y up",
        "flags": flags,
    }
    report(1.0, "done")
    return PostprocessResult(out.export(file_type="glb"), rep)


def clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Drop degenerate and duplicate faces; merge vertices closer than 1e-6 of the bbox."""
    digits = int(np.ceil(-np.log10(1e-6 * max(float(mesh.scale), 1e-12))))
    mesh.merge_vertices(digits_vertex=digits)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def drop_small_components(mesh: trimesh.Trimesh, ratio: float) -> tuple[trimesh.Trimesh, int]:
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh, 0
    vols = np.array([abs(p.volume) if p.is_watertight else p.convex_hull.volume for p in parts])
    keep = [p for p, v in zip(parts, vols, strict=True) if v >= ratio * vols.max()]
    return trimesh.util.concatenate(keep), len(parts) - len(keep)


def make_watertight(mesh: trimesh.Trimesh, fill_holes: bool) -> tuple[trimesh.Trimesh, str | None]:
    """Manifold3d when the mesh already is a manifold; else pymeshlab repair, then retry.

    Returns the mesh and what made it watertight, or None (mesh returned as is, still open).
    """
    m = _manifold(mesh)
    if m is not None:
        return _from_manifold(m), "manifold3d"
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    ms.meshing_repair_non_manifold_edges()
    # Close holes before splitting non-manifold vertices: holes meeting at a vertex otherwise
    # become one bow-tie boundary that close_holes leaves open. Close again after the split.
    for repair_vertices in (False, True):
        if repair_vertices:
            ms.meshing_repair_non_manifold_vertices()
        if fill_holes:
            ms.meshing_close_holes(maxholesize=100_000, newfaceselected=False)
    ms.meshing_remove_unreferenced_vertices()
    r = ms.current_mesh()
    repaired = trimesh.Trimesh(r.vertex_matrix(), r.face_matrix(), process=False)
    trimesh.repair.fix_normals(repaired)
    m = _manifold(repaired)
    return (_from_manifold(m), "pymeshlab+manifold3d") if m is not None else (repaired, None)


def _manifold(mesh: trimesh.Trimesh) -> manifold3d.Manifold | None:
    """The mesh as a valid manifold3d Manifold, or None if it is not one."""
    if not mesh.is_watertight:
        return None
    try:
        m = manifold3d.Manifold(
            manifold3d.Mesh(mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
        )
    except Exception:
        return None
    if m.status() != manifold3d.Error.NoError or m.is_empty():
        return None
    return m


def _from_manifold(m: manifold3d.Manifold) -> trimesh.Trimesh:
    out = m.to_mesh()
    return trimesh.Trimesh(np.asarray(out.vert_properties)[:, :3], out.tri_verts, process=False)


def orient(v: NDArray[np.float64], up_axis: Axis) -> NDArray[np.float64]:
    """Rotate so `up_axis` (input frame) points up, then into the print frame (+Z up)."""
    to_y = trimesh.geometry.align_vectors(AXES[up_axis], (0, 1, 0))[:3, :3]
    return yup_to_zup(v @ to_y.T)


def cut_and_scale(
    mesh: trimesh.Trimesh, opts: PostprocessOptions, flags: list[str]
) -> tuple[trimesh.Trimesh, float, float]:
    """Optional capped flat-base cut, then scale to mm and put it on z = 0, centred in XY.

    The cut depth is converted with the pre-cut scale; the final scale is taken after the
    cut, so the target size is exact and the cut depth is off by the same small ratio.
    """

    def mm_per_unit(m: trimesh.Trimesh) -> float:
        ext = m.extents
        return float(opts.target_height_mm / ext[2] if opts.target_height_mm else
                     opts.target_longest_mm / ext.max())  # fmt: skip

    cut_mm = 0.0
    if opts.base_cut_mm > 0:
        m = _manifold(mesh)
        if m is None:
            flags.append("base_cut_skipped_not_watertight")
        else:
            z0 = float(mesh.bounds[0, 2]) + opts.base_cut_mm / mm_per_unit(mesh)
            mesh = _from_manifold(m.trim_by_plane((0, 0, 1), z0))  # keeps z > z0, capped
            cut_mm = opts.base_cut_mm
    s = mm_per_unit(mesh)
    v = mesh.vertices * s
    lo, hi = v.min(0), v.max(0)
    v -= [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    return trimesh.Trimesh(v, mesh.faces, process=False), s, cut_mm


def thin_walls(mesh: trimesh.Trimesh, threshold: float) -> tuple[float, list[int]]:
    """Cast rays inward along the normal from sampled points; thin if the far side is closer
    than `threshold`. Returns the thin fraction and the faces those samples lie on."""
    m = _manifold(mesh)
    if m is None:
        return 0.0, []
    pts, face_idx = trimesh.sample.sample_surface_even(mesh, THIN_SAMPLES, seed=0)
    normals = mesh.face_normals[face_idx]
    eps = 1e-3 * threshold  # start just inside, so the ray does not hit its own face
    thin = np.array([
        bool(m.ray_cast(tuple(p - eps * n), tuple(p - threshold * n)))
        for p, n in zip(pts, normals, strict=True)
    ])  # fmt: skip
    return float(thin.mean()), sorted({int(i) for i in face_idx[thin]})


def overhang_fraction(mesh: trimesh.Trimesh) -> float:
    """Area fraction of faces facing down more than OVERHANG_DEG from vertical, off the bed."""
    nz = mesh.face_normals[:, 2]
    off_bed = mesh.triangles_center[:, 2] > mesh.bounds[0, 2] + BED_MM
    over = (nz < -np.cos(np.radians(OVERHANG_DEG))) & off_bed
    return float(mesh.area_faces[over].sum() / mesh.area)
