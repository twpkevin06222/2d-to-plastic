"""P3-SAM spike: automatic part segmentation (demo/auto_mask.py AutoMask) per fixture mesh.

Input: tests/fixtures/meshes/*.glb (written by scripts.spike.direct3d_s2).
"""

import os

import numpy as np
import trimesh

from scripts.spike._common import (
    MESHES,
    MODEL_DIR,
    THIRD_PARTY,
    add_path,
    measure,
    out_dir,
    save_results,
)

REPO = THIRD_PARTY / "Hunyuan3D-Part"
# Prompts decoded per batch. The repo default (32) OOMs on 32 GB at point_num=100k (needs ~31.5 GB).
PROMPT_BS = int(os.environ.get("P3SAM_PROMPT_BS", "8"))


def main() -> None:
    add_path(REPO / "XPart/partgen")
    add_path(REPO / "P3-SAM")
    add_path(REPO / "P3-SAM/demo")
    from models import sonata

    # build_P3SAM() downloads Sonata to the hard-coded download_root='/root/sonata'.
    load = sonata.load
    sonata.load = lambda *a, **kw: load(str(MODEL_DIR / "sonata/sonata.pth"))
    from auto_mask import AutoMask, set_seed

    results: dict = {"prompt_bs": PROMPT_BS}
    out = out_dir("p3sam")
    with measure(results, "load"):
        auto = AutoMask(str(MODEL_DIR / "Hunyuan3D-Part/p3sam/p3sam.safetensors"))

    for path in sorted(MESHES.glob("*.glb")):
        mesh = trimesh.load(path, force="mesh")
        set_seed(42)
        with measure(results, path.stem):
            aabb, face_ids, mesh = auto.predict_aabb(
                mesh,
                save_path=str(out / path.stem),
                is_parallel=False,
                show_info=False,
                prompt_bs=PROMPT_BS,
            )
        np.save(out / f"{path.stem}_face_ids.npy", face_ids)
        parts = np.unique(face_ids[face_ids >= 0])
        results[path.stem] |= {
            "faces": int(len(mesh.faces)),
            "parts": int(len(parts)),
            "unlabelled_faces": int((face_ids < 0).sum()),
        }
        print(path.stem, results[path.stem])
    save_results("p3sam", results)


if __name__ == "__main__":
    main()
