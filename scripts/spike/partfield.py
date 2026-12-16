"""PartField spike: feature field inference + agglomerative clustering, on the fixture meshes.

Runs the repo's own two CLI steps in-process (so VRAM is measured):
partfield_inference.py, then run_part_clustering.py with the README's settings for
generated meshes (--option 1 --with_knn True). Input: tests/fixtures/meshes/*.glb.
"""

import os
import runpy
import shutil
import sys

import matplotlib

from scripts.spike._common import (
    MESHES,
    MODEL_DIR,
    THIRD_PARTY,
    add_path,
    measure,
    out_dir,
    save_results,
)

REPO = THIRD_PARTY / "PartField"


def run(script: str, *args: str) -> None:
    sys.argv = [script, *args]
    runpy.run_path(str(REPO / script), run_name="__main__")


def main() -> None:
    results: dict = {}
    out = out_dir("partfield")
    data = out / "data"
    shutil.rmtree(data, ignore_errors=True)
    shutil.rmtree(out / "exp_results", ignore_errors=True)  # inference skips existing features
    shutil.copytree(MESHES, data)
    add_path(REPO)
    # The checkpoint pickles its yacs CfgNode config, which torch>=2.6's weights_only loader
    # cannot rebuild. Full unpickling runs code from the file: only for this pinned checkpoint.
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.chdir(out)  # the repo writes to ./exp_results
    # run_part_clustering.py calls matplotlib.cm.get_cmap, removed in matplotlib 3.9.
    matplotlib.cm.get_cmap = lambda name, lut=None: matplotlib.colormaps[name].resampled(lut)

    with measure(results, "features"):
        run(
            "partfield_inference.py",
            "-c", str(REPO / "configs/final/demo.yaml"),
            "--opts",
            "continue_ckpt", str(MODEL_DIR / "partfield/model_objaverse.ckpt"),
            "result_name", "partfield_features/spike",
            "dataset.data_path", str(data),
        )  # fmt: skip
    with measure(results, "clustering"):
        run(
            "run_part_clustering.py",
            "--root", "exp_results/partfield_features/spike",
            "--dump_dir", "exp_results/clustering/spike",
            "--source_dir", str(data),
            "--use_agglo", "True",
            "--max_num_clusters", "20",
            "--option", "1",
            "--with_knn", "True",
        )  # fmt: skip
    results["outputs"] = sorted(
        p.name for p in (out / "exp_results/clustering/spike").rglob("*") if p.is_file()
    )[:12]
    save_results("partfield", results)


if __name__ == "__main__":
    main()
