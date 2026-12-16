"""Run a pipeline stage from the command line, without the HTTP API.

uv run python scripts/run_stage.py segment --image x.jpg --text "mug" --out out/
uv run python scripts/run_stage.py segment --image x.jpg --point 250,300,1 --point 9,9,0 --out o/
uv run python scripts/run_stage.py segment --image x.jpg --out out/          # auto
"""

import argparse
import json
from pathlib import Path

from PIL import Image

from img2print.stages.segment import SegmentPrompt, segment


def floats(s: str) -> tuple[float, ...]:
    return tuple(float(v) for v in s.split(","))


def run_segment(args: argparse.Namespace) -> None:
    points = [(x, y, int(label)) for x, y, label in args.point] if args.point else None
    prompt = SegmentPrompt(args.text, points, args.box, args.mask_index)
    r = segment(Image.open(args.image), prompt, lambda pct, msg: print(f"{pct:4.0%} {msg}"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cutout.png").write_bytes(r.rgba_png)
    (out / "mask.png").write_bytes(r.mask_png)
    for i, c in enumerate(r.candidates):
        (out / f"candidate_{i}.png").write_bytes(c.preview_png)
    meta = {
        "chosen": r.chosen,
        "scores": [c.score for c in r.candidates],
        "bbox": r.bbox,
        "scale": r.scale,
        **r.meta,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), "->", out)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("segment")
    s.add_argument("--image", required=True)
    s.add_argument("--text")
    s.add_argument("--point", type=floats, action="append", help="x,y,label (1 or 0)")
    s.add_argument("--box", type=floats, help="x0,y0,x1,y1")
    s.add_argument("--mask-index", type=int)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=run_segment)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
