import numpy as np
import trimesh

from img2print.mesh.labels import (
    compact,
    face_neighbours,
    merge_small_regions,
    nearest_centroid_labels,
    smooth_labels,
)


def sphere() -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=3)  # 1280 faces


def halves(m: trimesh.Trimesh) -> np.ndarray:
    return (m.triangles_center[:, 0] > 0).astype(np.int64)


def test_neighbours_closed_mesh() -> None:
    m = sphere()
    nb = face_neighbours(m.face_adjacency, len(m.faces))
    assert nb.shape == (len(m.faces), 3) and (nb >= 0).all()
    for f in (0, 7, 500):  # symmetric: f is a neighbour of each of its neighbours
        assert all(f in nb[g] for g in nb[f])


def test_smoothing_removes_single_face_islands() -> None:
    m = sphere()
    labels = halves(m)
    nb = face_neighbours(m.face_adjacency, len(m.faces))
    islands: list[int] = []
    for f in range(len(m.faces)):  # single faces inside part 0, not touching each other
        near = {f, *nb[f].tolist()}
        if labels[f] == 0 and (labels[nb[f]] == 0).all() and not near & set(islands):
            islands.append(f)
    islands = islands[:5]
    noisy = labels.copy()
    noisy[islands] = 7
    out = smooth_labels(noisy, nb, iterations=2)
    assert not (out == 7).any()
    assert (out == labels).mean() > 0.99  # the real boundary barely moves


def test_smoothing_fills_unlabelled_and_zero_iterations_is_identity() -> None:
    m = sphere()
    nb = face_neighbours(m.face_adjacency, len(m.faces))
    labels = halves(m)
    noisy = labels.copy()
    noisy[::50] = -1
    assert np.array_equal(smooth_labels(noisy, nb, 0), noisy)
    assert not (smooth_labels(noisy, nb, 3) == -1).any()


def test_merge_small_regions_into_largest_neighbour() -> None:
    m = sphere()
    labels = halves(m)
    nb = face_neighbours(m.face_adjacency, len(m.faces))
    f = int(np.flatnonzero(labels == 1)[100])
    patch = [f, *nb[f].tolist()]
    labels[patch] = 2  # a 4-face part inside part 1
    labels[np.flatnonzero(labels == 0)[:3]] = -1  # unlabelled faces
    out = merge_small_regions(labels, m.face_adjacency, min_faces=10)
    assert (out[patch] == 1).all() and not (out == -1).any()
    assert set(np.unique(out)) == {0, 1}


def test_compact_orders_by_size() -> None:
    labels = np.array([5, 5, 9, 9, 9, 2])
    new, mapping = compact(labels)
    assert new.tolist() == [1, 1, 0, 0, 0, 2] and mapping == {9: 0, 5: 1, 2: 2}


def test_nearest_centroid_mapping() -> None:
    m = sphere()
    pts, face_idx = trimesh.sample.sample_surface(m, 20_000, seed=0)
    point_labels = halves(m)[face_idx]
    out = nearest_centroid_labels(pts, point_labels, m.triangles_center)
    assert (out == halves(m)).mean() > 0.97  # only faces on the cut may differ
    exact = nearest_centroid_labels(m.triangles_center, np.arange(len(m.faces)), m.triangles_center)
    assert np.array_equal(exact, np.arange(len(m.faces)))
