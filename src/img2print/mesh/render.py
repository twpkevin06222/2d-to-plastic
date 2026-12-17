"""Orthographic CPU rendering (PIL polygon fill) for view checks: silhouettes and flat shading.

Camera at yaw θ (degrees) sits on the direction (sin θ, 0, cos θ) around the +Y axis and looks
at the origin: yaw 0 looks from +Z towards -Z with +X to the right of the image, yaw 90 looks
from +X with -Z to the right. Image rows go down, so +Y is up in the picture.
"""

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw

Verts = NDArray[np.float64]
Faces = NDArray[np.int64]


def project(v: Verts, yaw_deg: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(N, 2) image-plane x, y (y up) and (N,) depth (larger = nearer the camera)."""
    t = np.radians(yaw_deg)
    right = np.array([np.cos(t), 0.0, -np.sin(t)])
    toward_camera = np.array([np.sin(t), 0.0, np.cos(t)])
    return np.stack([v @ right, v[:, 1]], 1), v @ toward_camera


def _pixels(xy: NDArray[np.float64], size: int, margin: float) -> NDArray[np.float64]:
    """Fit the projected points into a size x size image, keeping the aspect ratio."""
    lo, hi = xy.min(0), xy.max(0)
    scale = size * (1 - 2 * margin) / max(float((hi - lo).max()), 1e-9)
    px = (xy - (lo + hi) / 2) * scale + size / 2
    px[:, 1] = size - px[:, 1]  # y up -> rows down
    return np.asarray(px, np.float64)


def silhouette(
    v: Verts, f: Faces, yaw_deg: float, size: int, margin: float = 0.05
) -> NDArray[np.bool_]:
    """(size, size) bool mask of the mesh seen from yaw_deg, fitted to the image."""
    px = _pixels(project(v, yaw_deg)[0], size, margin)
    img = Image.new("1", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for tri in px[f]:
        draw.polygon([tuple(p) for p in tri], fill=1)
    return np.asarray(img, bool)


def shaded(v: Verts, f: Faces, yaw_deg: float, size: int, margin: float = 0.1) -> Image.Image:
    """RGBA grey render, Lambert shading from a light above-left of the camera (painter's
    algorithm: faces drawn far to near, so no z-buffer)."""
    xy, depth = project(v, yaw_deg)
    px = _pixels(xy, size, margin)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    t = np.radians(yaw_deg)
    cam = np.array([np.sin(t), 0.0, np.cos(t)])
    light = cam + np.array([-np.cos(t), 1.0, np.sin(t)]) * 0.6  # up and to the image left
    light /= np.linalg.norm(light)
    grey = (40 + 200 * np.clip(n @ light, 0, 1)).astype(int)
    img = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    draw = ImageDraw.Draw(img)
    for i in np.argsort(depth[f].mean(1)):
        if n[i] @ cam <= 0:
            continue  # back face
        g = int(grey[i])
        draw.polygon([tuple(p) for p in px[f[i]]], fill=(g, g, g, 255))
    return img
