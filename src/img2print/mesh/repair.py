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
