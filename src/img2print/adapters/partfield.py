"""PartField adapter: feature field + agglomerative clustering into a chosen number of parts.

Licence: NVIDIA License, non-commercial research/education only (docs/compat.md, PartField).

Runs the repo's own two CLI steps in a subprocess: they write to ./exp_results, the checkpoint
needs full (unsafe) unpickling, and matplotlib needs a shim; a subprocess keeps all three, and
the ~11 GB of VRAM, out of the server. Nothing stays loaded between calls.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from numpy.typing import NDArray

from img2print.config import get_settings
from img2print.core.models import model_manager
from img2print.mesh.labels import nearest_centroid_labels
from img2print.mesh.repair import decimate

REPO = Path(__file__).resolve().parents[3] / "third_party/PartField"
# VRAM scales with faces (n_point_per_face=1000): 100k faces = 10.9 GB, 300k OOMs.
MAX_FACES = 100_000

_RUN = """
import runpy, sys, matplotlib
repo, ckpt, data, k = sys.argv[1:]
sys.path.insert(0, repo)
# run_part_clustering.py calls matplotlib.cm.get_cmap, removed in matplotlib 3.9
matplotlib.cm.get_cmap = lambda name, lut=None: matplotlib.colormaps[name].resampled(lut)
def run(script, *args):
    sys.argv = [script, *args]
    runpy.run_path(f"{repo}/{script}", run_name="__main__")
run("partfield_inference.py", "-c", f"{repo}/configs/final/demo.yaml", "--opts",
    "continue_ckpt", ckpt, "result_name", "partfield_features/run", "dataset.data_path", data)
run("run_part_clustering.py", "--root", "exp_results/partfield_features/run",
    "--dump_dir", "exp_results/clustering/run", "--source_dir", data, "--use_agglo", "True",
    "--max_num_clusters", k, "--option", "1", "--with_knn", "True")
"""


def load(device: str) -> None:
    """Nothing to load in-process: each call runs in its own subprocess."""


def unload() -> None:
    """Nothing stays loaded."""


def cluster(mesh: trimesh.Trimesh, n_parts: int) -> NDArray[np.int64]:
    """Per-face labels with `n_parts` clusters."""
    if not 1 <= n_parts <= 50:
        raise ValueError("n_parts must be between 1 and 50")
    model_manager.unload_all()  # the subprocess needs the VRAM; the manager cannot see it
    v, f = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    if len(f) > MAX_FACES:
        v, f = decimate(v, f, MAX_FACES)
    small = trimesh.Trimesh(v, f, process=False)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        data.mkdir()
        small.export(data / "mesh.glb")
        # The checkpoint pickles its yacs config, which torch>=2.6's weights_only loader cannot
        # rebuild; full unpickling runs code from the file: accepted for this pinned revision.
        env = os.environ | {"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
        ckpt = str(get_settings().model_dir / "partfield/model_objaverse.ckpt")
        args = [sys.executable, "-c", _RUN, str(REPO), ckpt, str(data), str(n_parts)]
        proc = subprocess.run(args, cwd=tmp, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"PartField failed:\n{proc.stderr[-3000:]}")
        out = Path(tmp) / f"exp_results/clustering/run/cluster_out/mesh_0_{n_parts:02d}.npy"
        labels: NDArray[np.int64] = np.load(out).astype(np.int64)
    if len(labels) != len(small.faces):
        raise RuntimeError(f"PartField returned {len(labels)} labels for {len(f)} faces")
    if small.faces.shape == mesh.faces.shape:
        return labels
    return nearest_centroid_labels(small.triangles_center, labels, mesh.triangles_center)
