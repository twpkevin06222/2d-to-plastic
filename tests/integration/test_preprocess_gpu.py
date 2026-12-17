"""A/B: generate from the cutout and from its classical "remove colour, keep shading" image.

Saves both GLBs and preview renders to outputs/ab_preprocess/ to compare by eye; asserts only
that both complete. Needs tests/fixtures/cutouts/dog.png (a segment cutout of a dog with
brown / white markings; not committed).
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from img2print.stages.generate import generate
from img2print.stages.preprocess import PreprocessOptions, preprocess

DOG = Path(__file__).parents[1] / "fixtures/cutouts/dog.png"
OUT = Path("outputs/ab_preprocess")
SEED = 0


def render(glb: bytes, path: Path) -> None:
    """Front view (+Z towards the camera, +Y up), off-screen."""
    import pyvista as pv

    mesh = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")
    faces = np.hstack([np.full((len(mesh.faces), 1), 3), mesh.faces]).ravel()
    p = pv.Plotter(off_screen=True, window_size=(800, 800))
    p.add_mesh(
        pv.PolyData(np.asarray(mesh.vertices), faces), color="lightgrey", smooth_shading=True
    )
    p.view_xy()
    p.set_background("white")
    p.screenshot(str(path))
    p.close()


@pytest.mark.gpu
@pytest.mark.skipif(not DOG.exists(), reason="needs tests/fixtures/cutouts/dog.png")
def test_ab_cutout_vs_classical_preprocess_1024() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cutout = Image.open(DOG).convert("RGBA")
    pre = preprocess(cutout, PreprocessOptions(mode="shading_classical"), lambda p, m: None)
    variants = {"cutout": cutout, "shading_classical": Image.open(io.BytesIO(pre.rgba_png))}
    for name, img in variants.items():
        img.save(OUT / f"{name}_input.png")
        r = generate(img, lambda p, m: None, 1024, seed=SEED)
        assert r.meta["faces"] > 0 and r.meta["seed"] == SEED
        (OUT / f"{name}.glb").write_bytes(r.glb)
        (OUT / f"{name}_meta.json").write_text(json.dumps(r.meta | {"input_variant": name}))
        render(r.glb, OUT / f"{name}_preview.png")
