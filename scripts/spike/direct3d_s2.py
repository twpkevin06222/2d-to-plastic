"""Direct3D-S2 spike: RGBA cutout -> mesh at sdf_resolution 512 and 1024, per fixture cutout.

Input: tests/fixtures/cutouts/*.png (written by scripts.spike.birefnet).
Also writes a 20k-face GLB per object to tests/fixtures/meshes/ (input of the part spikes).
"""

import pymeshlab
import torch
import trimesh
from PIL import Image

from scripts.spike._common import (
    CUTOUTS,
    MESHES,
    MODEL_DIR,
    THIRD_PARTY,
    add_path,
    measure,
    out_dir,
    save_results,
)

SEED = 42
FIXTURE_FACES = 20_000


def decimate(mesh: trimesh.Trimesh, faces: int) -> trimesh.Trimesh:
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=faces, preservetopology=True)
    m = ms.current_mesh()
    return trimesh.Trimesh(m.vertex_matrix(), m.face_matrix())


def main() -> None:
    add_path(THIRD_PARTY / "Direct3D-S2")  # not pip-installable: no top-level __init__.py
    from direct3d_s2.pipeline import Direct3DS2Pipeline

    results: dict = {}
    out = out_dir("direct3d_s2")
    MESHES.mkdir(parents=True, exist_ok=True)
    with measure(results, "load"):
        pipe = Direct3DS2Pipeline.from_pretrained(str(MODEL_DIR / "Direct3D-S2/direct3d-s2-v-1-1"))
        pipe.to("cuda")

    for path in sorted(CUTOUTS.glob("*.png")):
        image = Image.open(path)
        assert image.mode == "RGBA", "cutouts must carry alpha, else the pipeline re-runs BiRefNet"
        for res in (512, 1024):
            key = f"{path.stem}/{res}"
            gen = torch.Generator("cuda").manual_seed(SEED)
            with measure(results, key):
                mesh = pipe(image, sdf_resolution=res, generator=gen, remesh=False)["mesh"]
            mesh.export(out / f"{path.stem}_{res}.glb")
            results[key] |= {
                "faces": int(len(mesh.faces)),
                "watertight": bool(mesh.is_watertight),
                "extents": [round(float(e), 3) for e in mesh.extents],
            }
            print(key, results[key])
            torch.cuda.empty_cache()
        decimate(mesh, FIXTURE_FACES).export(MESHES / f"{path.stem}.glb")
    save_results("direct3d_s2", results)


if __name__ == "__main__":
    main()
