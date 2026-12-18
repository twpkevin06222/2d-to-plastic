"""README visuals: the view cutouts, and a turntable of Direct3D-S2 next to Hunyuan3D-2mv, both
generated from the front cutout only with the same seed.

    uv run python -m scripts.readme_visuals --front f.png --back b.png --right r.png [--seed 42]

Generates through the running app (docker compose up, or make dev) at --url, caches the meshes
in outputs/readme_visuals/ by front image and seed (--regen to redo them), and writes
docs/images/readme_views.png and docs/images/readme_turntable.gif.
"""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

import httpx
import numpy as np
import pyvista as pv
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/images"
CACHE = ROOT / "outputs/readme_visuals"
BG = (255, 255, 255)
INK = (90, 90, 90)
MODELS = {  # label -> generate options besides the seed; each model's defaults in the app
    "Direct3D-S2": {"generator": "direct3d_s2", "resolution": 512, "steps": 50},
    "Hunyuan3D-2mv": {"generator": "hunyuan3d_2mv", "octree_resolution": 380, "steps": 50},
}


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def label(img: Image.Image, text: str, size: int, top: bool) -> Image.Image:
    """img with a centred caption band above or below it."""
    band = int(size * 1.8)
    out = Image.new("RGB", (img.width, img.height + band), BG)
    out.paste(img, (0, band if top else 0))
    draw = ImageDraw.Draw(out)
    y = band / 2 if top else img.height + band / 2
    draw.text((img.width / 2, y), text, fill=INK, font=font(size), anchor="mm")
    return out


def tile(cutout: Image.Image, size: int) -> Image.Image:
    """The cutout cropped to its alpha, fitted into a size x size white tile."""
    rgba = cutout.convert("RGBA")
    bbox = rgba.getchannel("A").getbbox()
    if bbox is None:
        raise ValueError("empty cutout")
    rgba = rgba.crop(bbox)
    rgba.thumbnail((int(size * 0.9), int(size * 0.9)), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (size, size), BG)
    out.paste(rgba, ((size - rgba.width) // 2, (size - rgba.height) // 2), rgba)
    return out


def views_strip(paths: dict[str, Path], size: int = 300) -> Image.Image:
    tiles = [label(tile(Image.open(p), size), name, 22, top=False) for name, p in paths.items()]
    out = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height), BG)
    for i, t in enumerate(tiles):
        out.paste(t, (i * t.width, 0))
    return out


def generate(url: str, front: Path, options: dict) -> bytes:
    """One /api/generate run on the front view; returns the GLB."""
    with httpx.Client(timeout=900) as client, front.open("rb") as f:
        files = {"view_front": (front.name, f, "image/png")}
        data = {"options": json.dumps(options)}
        with client.stream("POST", f"{url}/api/generate", files=files, data=data) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] == "progress":
                    print(f"  {event['pct']:4.0%} {event['msg']}", flush=True)
                elif event["type"] == "error":
                    raise RuntimeError(f"{options['generator']}: {event['message']}")
                else:
                    return base64.b64decode(event["data"]["glb"])
    raise RuntimeError("stream ended without a result")


def load(glb: bytes) -> pv.PolyData:
    """The mesh standing on y = 0, its vertical axis through the origin (the turntable axis)."""
    m = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh")
    v = np.asarray(m.vertices, float)
    lo, hi = v.min(0), v.max(0)
    v -= [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]
    faces = np.hstack([np.full((len(m.faces), 1), 3), m.faces]).ravel()
    return pv.PolyData(v, faces)


def turntable(meshes: dict[str, pv.PolyData], frames: int, size: int) -> list[Image.Image]:
    """Frames of every mesh turning once around the vertical axis, side by side. Fixed
    orthographic camera on +Z (the front), fixed lights, one scale for all meshes and angles."""
    radius = max(float(np.linalg.norm(m.points[:, [0, 2]], axis=1).max()) for m in meshes.values())
    height = max(float(m.points[:, 1].max()) for m in meshes.values())
    half = 0.55 * max(height, 2 * radius)  # parallel scale = half the view height
    panels = []
    for mesh in meshes.values():
        p = pv.Plotter(off_screen=True, window_size=(size, size))
        p.background_color = "white"
        actor = p.add_mesh(mesh, color="#cfc9bf", smooth_shading=True, specular=0.15)
        p.enable_parallel_projection()
        p.camera.focal_point = (0, height / 2, 0)
        p.camera.position = (0, height / 2, 10)
        p.camera.up = (0, 1, 0)
        p.camera.parallel_scale = half
        shots = []
        for i in range(frames):
            actor.orientation = (0, 360 * i / frames, 0)  # degrees about +Y
            p.render()
            shots.append(Image.fromarray(p.screenshot(return_img=True)).convert("RGB"))
        p.close()
        panels.append(shots)
    out = []
    for i in range(frames):
        row = [
            label(shots[i], name, 22, top=True) for name, shots in zip(meshes, panels, strict=True)
        ]
        frame = Image.new("RGB", (sum(r.width for r in row), row[0].height), BG)
        for j, r in enumerate(row):
            frame.paste(r, (j * r.width, 0))
        out.append(frame)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for v in ("front", "back", "right"):
        ap.add_argument(f"--{v}", type=Path, required=True, help=f"{v} view: RGBA cutout PNG")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--frames", type=int, default=72, help="per turn (72 = 5 degrees a frame)")
    ap.add_argument("--size", type=int, default=360, help="px per panel")
    ap.add_argument("--regen", action="store_true", help="generate again, ignoring the cache")
    args = ap.parse_args()
    pv.OFF_SCREEN = True
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    views = views_strip({"front": args.front, "back": args.back, "right": args.right})
    views.save(OUT / "readme_views.png", optimize=True)
    print(f"views -> {OUT / 'readme_views.png'}")

    front_id = hashlib.sha256(args.front.read_bytes()).hexdigest()[:8]
    meshes = {}
    for name, opts in MODELS.items():
        path = CACHE / f"{opts['generator']}_{front_id}_seed{args.seed}.glb"
        if args.regen or not path.exists():
            print(f"{name}: generating from the front view, seed {args.seed}")
            path.write_bytes(generate(args.url, args.front, {**opts, "seed": args.seed}))
        meshes[name] = load(path.read_bytes())
        print(f"{name}: {meshes[name].n_cells:,} faces ({path})")

    frames = turntable(meshes, args.frames, args.size)
    caption = f"front photo only, seed {args.seed}"
    frames = [label(f, caption, 18, top=False) for f in frames]
    gif = OUT / "readme_turntable.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=80, loop=0, optimize=True)
    print(f"turntable -> {gif} ({gif.stat().st_size / 1e6:.1f} MB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
