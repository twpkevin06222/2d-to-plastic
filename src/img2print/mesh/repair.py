"""Mesh repair helpers (pymeshlab-backed)."""

import numpy as np
import pymeshlab
from numpy.typing import NDArray

Verts = NDArray[np.float64]
Faces = NDArray[np.int64]


def decimate(v: Verts, f: Faces, faces: int) -> tuple[Verts, Faces]:
    """Quadric edge collapse to `faces` triangles, keeping topology and open boundaries."""
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(v, f))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=faces, preservetopology=True, preserveboundary=True
    )
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix().astype(np.int64)


def close_holes(v: Verts, f: Faces) -> tuple[Verts, Faces, NDArray[np.bool_]]:
    """Close every open boundary; returns the mesh and a mask of the new (cap) faces.

    Holes are closed before non-manifold vertices are split, then again: two holes meeting at
    a vertex otherwise form one bow-tie boundary that close_holes leaves open. Original faces
    keep their order; caps are appended.
    """
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(v, f))
    caps = np.zeros(len(f), bool)
    for repair_vertices in (False, True):
        if repair_vertices:
            ms.meshing_repair_non_manifold_vertices()
        # With its self-intersection check on, the filter leaves parts of a long, curved cut
        # open rather than add a cap triangle that crosses the surface; a closed part matters
        # more here (one 3MF volume each), and parts.py reports is_volume per part.
        ms.meshing_close_holes(maxholesize=1_000_000, newfaceselected=True, selfintersection=False)
        sel = ms.current_mesh().face_selection_array()
        caps = np.concatenate([caps, np.zeros(len(sel) - len(caps), bool)]) | sel
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix().astype(np.int64), caps
