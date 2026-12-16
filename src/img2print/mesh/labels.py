"""Per-face part labels: cleanup, smoothing, compaction, transfer from point samples."""

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

Labels = NDArray[np.int64]
Pairs = NDArray[np.int64]  # (E, 2) adjacent face pairs, as trimesh's mesh.face_adjacency
UNLABELLED = -1


def face_neighbours(adjacency: Pairs, n_faces: int) -> NDArray[np.int64]:
    """(F, K) neighbour indices per face, padded with -1 (K = 3 on a closed manifold)."""
    a = np.concatenate([adjacency, adjacency[:, ::-1]]).astype(np.int64)
    a = a[np.argsort(a[:, 0], kind="stable")]
    counts = np.bincount(a[:, 0], minlength=n_faces)
    out = np.full((n_faces, max(int(counts.max(initial=0)), 1)), -1, np.int64)
    starts = np.cumsum(counts) - counts
    out[a[:, 0], np.arange(len(a)) - starts[a[:, 0]]] = a[:, 1]
    return out


def smooth_labels(labels: Labels, neighbours: NDArray[np.int64], iterations: int) -> Labels:
    """Majority vote over each face and its edge neighbours, `iterations` times.

    A face switches only when another label has strictly more votes than its own, so ties keep
    boundaries still; single-face islands disappear; unlabelled faces take any labelled
    neighbour's label.
    """
    labels = labels.copy()
    rows = np.arange(len(labels))
    for _ in range(iterations):
        nb = np.where(neighbours >= 0, labels[np.maximum(neighbours, 0)], -2)
        vals = np.concatenate([labels[:, None], nb], axis=1)
        votes = (vals[:, :, None] == vals[:, None, :]).sum(axis=2)
        votes[vals < 0] = 0  # padding and unlabelled never win
        best = votes.argmax(axis=1)
        new = np.where(votes[rows, best] > votes[:, 0], vals[rows, best], labels)
        if np.array_equal(new, labels):
            break
        labels = new
    return labels


def merge_small_regions(labels: Labels, adjacency: Pairs, min_faces: int) -> Labels:
    """Relabel connected same-label regions under `min_faces` faces (and unlabelled regions)
    with the label of their largest neighbouring region, until none is left."""
    labels = labels.copy()
    n = len(labels)
    a, b = adjacency[:, 0], adjacency[:, 1]
    for _ in range(1000):
        same = labels[a] == labels[b]
        graph = coo_matrix((np.ones(int(same.sum())), (a[same], b[same])), shape=(n, n))
        _, region = connected_components(graph, directed=False)
        size = np.bincount(region)
        region_label = np.zeros(len(size), np.int64)
        region_label[region] = labels
        small = (size < min_faces) | (region_label == UNLABELLED)
        # neighbour regions across label boundaries, both directions
        ra, rb = region[a[~same]], region[b[~same]]
        src, dst = np.concatenate([ra, rb]), np.concatenate([rb, ra])
        keep = small[src] & (region_label[dst] != UNLABELLED)
        src, dst = src[keep], dst[keep]
        if len(src) == 0:
            break  # nothing small left, or only isolated pieces with no neighbour
        order = np.lexsort((size[dst], src))  # per src, largest neighbour last
        src, dst = src[order], dst[order]
        last = np.r_[src[1:] != src[:-1], True]
        target = np.full(len(size), -1, np.int64)
        target[src[last]] = region_label[dst[last]]
        move = target[region] >= 0
        labels[move] = target[region][move]
    return labels


def compact(labels: Labels) -> tuple[Labels, dict[int, int]]:
    """Renumber labels 0..K-1 by descending face count; returns the labels and old -> new."""
    old, counts = np.unique(labels, return_counts=True)
    order = old[np.argsort(-counts, kind="stable")]
    mapping = {int(o): i for i, o in enumerate(order)}
    lut = np.searchsorted(old, labels)
    new = np.array([mapping[int(o)] for o in old], np.int64)
    return new[lut], mapping


def nearest_centroid_labels(
    points: NDArray[np.float64], point_labels: Labels, centroids: NDArray[np.float64]
) -> Labels:
    """Label each face by the sample point nearest its centroid."""
    _, idx = cKDTree(points).query(centroids, workers=-1)
    return np.asarray(point_labels[idx], np.int64)
