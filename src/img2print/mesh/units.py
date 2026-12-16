"""Unit and axis conversions. GLB interchange: metres, +Y up (glTF). Print: millimetres, +Z up.

Y-up -> Z-up is +90 degrees about X: (x, y, z) -> (x, -z, y). glTF's +Z (the front, towards the
viewer) becomes -Y, the front in Bambu Studio and Blender.
"""

import numpy as np
from numpy.typing import NDArray

MM_PER_M = 1000.0
Y_UP_TO_Z_UP: NDArray[np.float64] = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
Z_UP_TO_Y_UP: NDArray[np.float64] = Y_UP_TO_Z_UP.T


def m_to_mm(v: NDArray[np.float64]) -> NDArray[np.float64]:
    return v * MM_PER_M


def mm_to_m(v: NDArray[np.float64]) -> NDArray[np.float64]:
    return v / MM_PER_M


def yup_to_zup(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Points (N, 3) from the glTF frame to the print frame."""
    return v @ Y_UP_TO_Z_UP.T


def zup_to_yup(v: NDArray[np.float64]) -> NDArray[np.float64]:
    """Points (N, 3) from the print frame to the glTF frame."""
    return v @ Z_UP_TO_Y_UP.T
