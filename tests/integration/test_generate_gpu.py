import io
from pathlib import Path

import pytest
import trimesh
from PIL import Image

from img2print.config import get_settings
from img2print.stages.generate import generate

CUTOUTS = Path(__file__).parents[1] / "fixtures/cutouts"


@pytest.mark.gpu
def test_generate_duck_512_real_model() -> None:
    r = generate(Image.open(CUTOUTS / "rubber_duck.png"), lambda p, m: None, 512, seed=42)
    mesh = trimesh.load(io.BytesIO(r.glb), file_type="glb", force="mesh")
    assert 0 < len(mesh.faces) <= get_settings().generate_max_faces
    assert r.meta["faces"] == len(mesh.faces) and r.meta["seed"] == 42
    assert mesh.extents[1] == pytest.approx(1.0)
