from pathlib import Path

import pytest

from img2print.stages.parts import segment_parts

MESHES = Path(__file__).parents[1] / "fixtures/meshes"


@pytest.mark.gpu
def test_p3sam_auto_toy_car() -> None:
    glb = (MESHES / "toy_car.glb").read_bytes()  # 20k faces
    r = segment_parts(glb, "auto", seed=42, report=lambda p, m: None, min_part_faces=50)
    assert r.meta["model"] == "p3sam" and r.meta["n_parts"] >= 4  # wheels, body, seat...
    assert len(r.labels) == 20_000
    assert r.meta["all_watertight"]
    assert sum(p["faces"] for p in r.parts) == 20_000
