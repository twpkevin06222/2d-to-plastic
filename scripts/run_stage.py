"""Run a pipeline stage from the command line, without the HTTP API.

uv run python scripts/run_stage.py segment --image x.jpg --text "mug" --out out/
uv run python scripts/run_stage.py segment --image x.jpg --point 250,300,1 --point 9,9,0 --out o/
uv run python scripts/run_stage.py segment --image x.jpg --out out/          # auto
uv run python scripts/run_stage.py generate --image out/cutout.png --resolution 512 --out out/
uv run python scripts/run_stage.py postprocess --glb out/mesh.glb --height-mm 80 --out out/
"""

import argparse
import json
from pathlib import Path

import anyio
import anyio.to_thread
from PIL import Image

from img2print.core.gpu import gpu_job
from img2print.stages.generate import generate
from img2print.stages.postprocess import PostprocessOptions, postprocess
from img2print.stages.segment import SegmentPrompt, segment


def report(pct: float, msg: str) -> None:
    print(f"{pct:4.0%} {msg}", flush=True)


def floats(s: str) -> tuple[float, ...]:
    return tuple(float(v) for v in s.split(","))


def run_segment(args: argparse.Namespace) -> None:
    points = [(x, y, int(label)) for x, y, label in args.point] if args.point else None
    prompt = SegmentPrompt(args.text, points, args.box, args.mask_index)
    r = segment(Image.open(args.image), prompt, report)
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


def run_generate(args: argparse.Namespace) -> None:
    r = generate(
        Image.open(args.image), report, args.resolution, args.steps, args.guidance, args.seed
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "mesh.glb").write_bytes(r.glb)
    (out / "meta.json").write_text(json.dumps(r.meta, indent=2))
    print(json.dumps(r.meta), "->", out)


def run_postprocess(args: argparse.Namespace) -> None:
    opts = PostprocessOptions(
        target_height_mm=args.height_mm,
        target_longest_mm=args.longest_mm,
        base_cut_mm=args.base_cut_mm,
        up_axis=args.up_axis,
        nozzle_mm=args.nozzle_mm,
        smooth_iterations=args.smooth,
    )
    r = postprocess(Path(args.glb).read_bytes(), opts, report)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "print.glb").write_bytes(r.glb)
    (out / "report.json").write_text(json.dumps(r.report, indent=2))
    thin = r.report["thin_wall"]
    print(json.dumps(r.report | {"thin_wall": thin | {"face_indices": len(thin["face_indices"])}}))


async def on_gpu(args: argparse.Namespace) -> None:
    async with gpu_job(args.stage):  # the same lock and worker thread the API uses
        await anyio.to_thread.run_sync(args.fn, args)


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
    g = sub.add_parser("generate")
    g.add_argument("--image", required=True, help="RGBA cutout from the segment stage")
    g.add_argument("--resolution", type=int, choices=(512, 1024), default=512)
    g.add_argument("--steps", type=int, default=50)
    g.add_argument("--guidance", type=float, default=7.0)
    g.add_argument("--seed", type=int)
    g.add_argument("--out", required=True)
    g.set_defaults(fn=run_generate)
    pp = sub.add_parser("postprocess")
    pp.add_argument("--glb", required=True)
    pp.add_argument("--height-mm", type=float)
    pp.add_argument("--longest-mm", type=float)
    pp.add_argument("--base-cut-mm", type=float, default=0.0)
    pp.add_argument("--up-axis", default="+y")
    pp.add_argument("--nozzle-mm", type=float, default=0.4)
    pp.add_argument("--smooth", type=int, default=0)
    pp.add_argument("--out", required=True)
    pp.set_defaults(fn=run_postprocess)
    args = p.parse_args()
    if args.stage == "postprocess":
        args.fn(args)  # CPU only: no GPU lock
    else:
        anyio.run(on_gpu, args)


if __name__ == "__main__":
    main()
