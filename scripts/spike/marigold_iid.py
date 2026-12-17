"""Marigold-IID (lighting v1-1) spike: cutout -> shading, then the preprocess stage's model mode
next to its classical mode, per fixture cutout (and any extra cutout paths given).

Writes outputs/spike/marigold_iid/<name>.png: cutout | classical | model | model shading.
"""

import io
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from img2print.adapters import intrinsic
from img2print.stages.preprocess import PreprocessOptions, preprocess
from scripts.spike._common import CUTOUTS, measure, out_dir, save_results


def main() -> None:
    results: dict = {
        "revision": "08c3930bb641abf786ba44ce92547507ebefbc16",
        "steps": intrinsic.STEPS,
    }
    out = out_dir("marigold_iid")
    with measure(results, "load"):
        pipe = intrinsic.model_manager.get(intrinsic.NAME)
    results["target_properties"] = pipe.target_properties
    paths = sorted(CUTOUTS.glob("*.png")) + [Path(p) for p in sys.argv[1:]]
    for i, path in enumerate(paths):
        cutout = Image.open(path).convert("RGBA")
        key = f"{path.stem}/shading" + ("_first" if i == 0 else "")
        with torch.no_grad(), measure(results, key):
            shading = intrinsic.shading(cutout)
        results[f"{path.stem}/info"] = {"size": cutout.size, "max": float(shading.max())}
        tiles = [cutout]
        for mode in ("shading_classical", "shading_model"):
            r = preprocess(
                cutout, PreprocessOptions(mode=mode), lambda p, m: None, intrinsic.shading
            )
            tiles.append(Image.open(io.BytesIO(r.rgba_png)))
        s = np.clip(shading / 1.5, 0, 1) * 255
        tiles.append(Image.fromarray(s.astype(np.uint8)).convert("RGBA"))
        w, h = cutout.size
        strip = Image.new("RGBA", (w * len(tiles), h), "white")
        for j, t in enumerate(tiles):
            strip.alpha_composite(t.convert("RGBA"), (w * j, 0))
        strip.convert("RGB").save(out / f"{path.stem}.png")
    save_results("marigold_iid", results)


if __name__ == "__main__":
    main()
