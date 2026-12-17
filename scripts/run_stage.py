"""Run a pipeline stage from the command line, without the HTTP API.

uv run python scripts/run_stage.py segment --image x.jpg --text "mug" --out out/
uv run python scripts/run_stage.py segment --image x.jpg --point 250,300,1 --point 9,9,0 --out o/
uv run python scripts/run_stage.py segment --image x.jpg --out out/          # auto
uv run python scripts/run_stage.py generate --image out/cutout.png --resolution 512 --out out/
uv run python scripts/run_stage.py generate --image f.png --view left=l.png --out out/  # 2 views
uv run python scripts/run_stage.py postprocess --glb out/mesh.glb --height-mm 80 --out out/
uv run python scripts/run_stage.py parts --glb out/print.glb --out out/              # P3-SAM auto
uv run python scripts/run_stage.py parts --glb out/parts.glb --point 0.01,0.03,0.02 --out o/
uv run python scripts/run_stage.py export --glb out/parts.glb --color 0=#1A1A1A --out out/
"""

import argparse
import json
from pathlib import Path

import anyio
import anyio.to_thread
from PIL import Image

from img2print.core.gpu import gpu_job
from img2print.stages.export_3mf import export
from img2print.stages.generate import generate
from img2print.stages.parts import segment_parts
from img2print.stages.postprocess import PostprocessOptions, postprocess
from img2print.stages.segment import SegmentPrompt, segment


def report(pct: float, msg: str) -> None:
    print(f"{pct:4.0%} {msg}", flush=True)


def floats(s: str) -> tuple[float, ...]:
    return tuple(float(v) for v in s.split(","))


def run_segment(args: argparse.Namespace) -> None:
    points = [(x, y, int(label)) for x, y, label in args.point] if args.point else None
    prompt = SegmentPrompt(args.text, points, args.box, args.mask_index)
    r = segment(Image.open(args.image), prompt, report, hard_edge=args.hard_edge)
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
    views = {"front": Image.open(args.image)} | {k: Image.open(p) for k, p in args.view or []}
    r = generate(
        views,
        report,
        args.resolution,
        args.steps,
        args.guidance,
        args.seed,
        generator=args.generator,
        octree_resolution=args.octree_resolution,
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


def run_parts(args: argparse.Namespace) -> None:
    r = segment_parts(
        Path(args.glb).read_bytes(),
        "click" if args.point else "auto",
        points=args.point,
        n_parts=args.n_parts,
        seed=args.seed,
        report=report,
        granularity=args.granularity,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "parts.glb").write_bytes(r.glb)
    (out / "parts.json").write_text(json.dumps({"meta": r.meta, "parts": r.parts}, indent=2))
    print(json.dumps(r.meta), "->", out)


def part_color(s: str) -> tuple[int, str]:
    part, _, color = s.partition("=")
    return int(part), color


def run_export(args: argparse.Namespace) -> None:
    r = export(Path(args.glb).read_bytes(), dict(args.color or []), fmt=args.format)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"model.{r.filename_ext}").write_bytes(r.data)
    meta = r.meta | {"warnings": r.warnings}
    (out / "export.json").write_text(json.dumps(meta, indent=2))
    for w in r.warnings:
        print("warning:", w)
    print(json.dumps(meta), "->", out / f"model.{r.filename_ext}")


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
    s.add_argument("--hard-edge", action="store_true", help="0/1 alpha; for fur and hair")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=run_segment)
    g = sub.add_parser("generate")
    g.add_argument("--image", required=True, help="RGBA cutout from the segment stage")
    g.add_argument("--resolution", type=int, choices=(512, 1024), default=512)
    g.add_argument("--steps", type=int, default=50)
    g.add_argument("--guidance", type=float, help="default: the model's own")
    g.add_argument(
        "--view", action="append", type=lambda s: s.split("=", 1), help="left|back|right=cutout.png"
    )
    g.add_argument("--generator", choices=("auto", "direct3d_s2", "hunyuan3d_2mv"), default="auto")
    g.add_argument("--octree-resolution", type=int, choices=(256, 380, 512), default=380)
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
    pa = sub.add_parser("parts")
    pa.add_argument("--glb", required=True, help="print.glb, or a parts.glb to refine")
    pa.add_argument("--point", type=floats, action="append", help="x,y,z (GLB metres): click")
    pa.add_argument("--n-parts", type=int, help="auto mode with PartField instead of P3-SAM")
    pa.add_argument("--granularity", choices=("small", "medium", "large"), help="click mask size")
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--out", required=True)
    pa.set_defaults(fn=run_parts)

    ex = sub.add_parser("export")
    ex.add_argument("--glb", required=True, help="parts.glb from the parts stage")
    ex.add_argument("--format", choices=("bambu_3mf", "3mf", "stl"), default="bambu_3mf")
    ex.add_argument(
        "--color",
        type=part_color,
        action="append",
        help="PART=#RRGGBB, repeatable; parts left out keep their colour from parts.glb",
    )
    ex.add_argument("--out", required=True)
    ex.set_defaults(fn=run_export)
    args = p.parse_args()
    if args.stage in ("postprocess", "export"):
        args.fn(args)  # CPU only: no GPU lock
    else:
        anyio.run(on_gpu, args)


if __name__ == "__main__":
    main()
