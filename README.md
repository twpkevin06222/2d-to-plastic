<img src="docs/images/readme_banner.png" alt="img2print: turn a photo into a multi-colour, print-ready 3MF for Bambu Lab">

# img2print

A local web tool that turns a photo of an object into a multi-colour, print-ready 3MF for
Bambu Lab printers (Bambu Studio + AMS). You upload a photo (or up to four views of the same
object: front, left, back, right), cut the object out, generate a 3D mesh from it, prepare it
for printing, split it into parts, give each part a filament, and download a 3MF that opens in
Bambu Studio with the parts and AMS colours already assigned.

Single user, single GPU, runs on your machine: nothing is uploaded anywhere.

## Demo

A rubber duck from photo to Bambu 3MF in 30 seconds: text-prompt segmentation, a Direct3D-S2
mesh, print prep, P3-SAM parts with filament colours, and export (model steps sped up):

[![Demo video: a rubber duck photo turned into a multi-colour Bambu 3MF](https://img.youtube.com/vi/bRVWlu7py5o/hqdefault.jpg)](https://www.youtube.com/watch?v=bRVWlu7py5o)

## Example

A dog photographed from the front, the back and its right side, cut out by SAM 3 with
**Hard edge**:

![Cutouts of a dog from the front, back and right](docs/images/readme_views.png)

The generated meshes, all with the same seed (42) and each model's default settings
(Direct3D-S2 at resolution 512, Hunyuan3D-2mv at octree resolution 380, 50 steps): both
generators from the **front photo alone**, then Hunyuan3D-2mv from the **front, back and right**
photos. The extra views reshape the profile, the tail and the raised head, which the dog holds
in the back and side photos:

![Direct3D-S2 and Hunyuan3D-2mv from the front photo, and Hunyuan3D-2mv from three views, turning 360 degrees](docs/images/readme_turntable.gif)

To redo the cutout strip and the turntable with your own cutouts, with the app running:
`uv run python -m scripts.readme_visuals --front f.png --back b.png --right r.png`.

And printed, on the printer's plate:

<img src="docs/images/readme_print.jpg" alt="The printed dog standing on the build plate of a 3D printer" width="400">

## Pipeline

```mermaid
flowchart LR
    photo(["photo<br/>(1 – 4 views)"]) --> seg["1 Segment<br/>SAM 3 + BiRefNet<br/>RGBA cutout per view"]
    seg --> pre["2 Preprocess (optional)<br/>remove colour, keep shading<br/>grey RGBA, same for all views"]
    pre --> gen["3 Generate<br/>1 view: Direct3D-S2<br/>2 – 4 views: Hunyuan3D-2mv<br/>mesh, geometry only"]
    gen --> prep["4 Print prep<br/>repair, decimate, scale to mm,<br/>flat base, printability report"]
    prep --> parts["5 Parts<br/>P3-SAM (or PartField)<br/>one closed volume per part"]
    parts --> exp["6 Export<br/>Bambu 3MF / 3MF / STL<br/>one filament per part"]
    exp --> file([.3mf])
```

| Stage | Endpoint | Runs on | Time on an RTX 5090 |
|---|---|---|---|
| Segment | `POST /api/segment` | GPU, ~9 GB | ~1 s |
| Mask edits | `POST /api/segment/apply-mask` (photo + edited mask) | CPU (GPU with `matte_edge`) | < 1 s |
| Preprocess | `POST /api/preprocess` (cutout + options) | CPU (GPU with `shading_model`) | < 1 s at 518 px |
| Generate | `POST /api/generate` (NDJSON progress) | GPU: Direct3D-S2 ~23 GB, Hunyuan3D-2mv ~6 GB | Direct3D-S2 25 – 40 s at 512, 1 – 2 min at 1024; Hunyuan3D-2mv 10 – 40 s |
| View check | in `/api/generate` for 2+ views; `POST /api/consistency` (mesh + view masks) | CPU | ~5 s for 3 views |
| Mask warnings | `POST /api/views/check` (view cutouts) | CPU | < 1 s |
| Print prep | `POST /api/postprocess` | CPU | 10 – 30 s |
| Parts | `POST /api/parts`, `/parts/merge`, `/parts/reassign` | GPU, ~12 GB | 15 – 20 s |
| Export | `POST /api/export` | CPU | ~1 s |

After segmenting you can fix the mask by hand in the Segment step: **Brush** adds, **Eraser**
removes (size slider; Ctrl+Z undoes, Ctrl+Y redoes), **Grow / Shrink** moves the whole outline
by N photo pixels; the overlay opacity is adjustable and **Reset to model mask** brings back
SAM 3's. **Hard edge** (on by default) makes the cutout fully opaque or fully transparent, with
no soft matte for the generator to turn into flaky sheets; untick it to keep soft edges.
**Apply mask** rebuilds the cutout from your mask as drawn: SAM 3 does not run again.
Optional: keep the largest piece, fill small holes, and refine a band around the edge with the
matting model (the only option that uses the GPU).

**Preprocess** (optional, default None) hands the generator a neutral grey image that keeps the
photo's light and shadow but not its colour markings: with the plain cutout, colour boundaries
(a white blaze next to brown fur) come out as ridges and folds in the mesh. The classical mode
clusters surface colours, divides each pixel's luminance by its colour's lit brightness, keeps
small dark features (eyes, nose) dark and smooths the result; sliders re-run it live, and a
before / after slider shows it next to the cutout with the colour-cluster and shading maps.
Markings that differ only in brightness with no colour (black vs white, grey vs white) can
stay as shading. With several views, every view gets the same preprocessing, and the step
warns when they differ. Generate shows which image it will use, with a toggle back to the
original cutout for A/B runs, and records `input_variant` and the preprocess options hash in
its meta.
Colours (part colours, export) always come from the original cutout, never the grey image.

**Multi-view.** The Segment step has a tab per view: **front** (required), **left**, **back**
and **right**, each with the full segment tools and **Copy prompt to all views**. Photograph the
same object in the same pose; "left" is the photo of the object's *own* left side (walk a
quarter turn to your right around it). Framing need not match: each view is recentred on its
own. Generate's **Generator** setting, **Auto** by default, uses Direct3D-S2 for one view and
Hunyuan3D-2mv for two or more; you can pick either (Direct3D-S2 takes the front view only).
Only one generator is in VRAM at a time. Hunyuan3D-2mv options: steps, octree resolution
(256 / 380 / 512: more detail, more time), guidance and seed; per-view checkboxes choose
which views go in. After a multi-view run, the **view check** renders the mesh's silhouette
from each view and compares it with that view's mask: IoU, an overlay, and a verdict (ok
≥ 0.85, check ≥ 0.70, else bad). If swapping left and right fits better, it says so and
offers **Swap left / right and regenerate**. A side view is what fixes the depth: on
Hunyuan3D-2's own sample views, the left view's IoU went from 0.70 (front only) to 0.87
(front + left). Measurements and the left / right test are in
[docs/compat.md](docs/compat.md#hunyuan3d-2mv-multi-view-shape-generation).

The API is documented, NDJSON event schema included, at http://localhost:8000/docs.

## Requirements

- Linux with an NVIDIA GPU of **32 GB** and a driver for **CUDA 13.0**. Tested on an
  **RTX 5090** (Blackwell, sm_120, 32 GB), Ubuntu 24.04, driver 595. The CUDA extensions are
  compiled for sm_120 only (`TORCH_CUDA_ARCH_LIST="12.0"`); other GPUs need a rebuild with their
  architecture, and Direct3D-S2 alone peaks at ~23 GB of VRAM.
- 64 GB of RAM to build (flash-attn's compile takes ~40 GB); 32 GB to run.
- ~19 GB of disk for model weights; the Docker image is ~14 GB, plus its build cache.
- A Hugging Face account with access granted to [facebook/sam3](https://huggingface.co/facebook/sam3)
  (gated), logged in with `hf auth login` or `HF_TOKEN` set.

## Quick start

Both ways need the model weights first. `scripts/download_models.py` fetches every model at the
revision pinned in [models.lock.json](models.lock.json) into `IMG2PRINT_MODEL_DIR` (default
`~/.cache/img2print/models`, ~18.8 GB), checks each file's SHA-256, and skips files that
already match. `--check` verifies without downloading.

### Docker

Needs Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).

```bash
git clone --recurse-submodules https://github.com/twpkevin06222/2d-to-plastic.git
cd 2d-to-plastic
mkdir -p outputs ~/.cache/img2print/models
docker compose build                     # first build: ~10 GB of downloads + ~1 h compiling CUDA extensions
docker compose run --rm -e HF_HUB_OFFLINE=0 -e HF_TOKEN img2print \
    python scripts/download_models.py    # or run it with uv on the host, see below
docker compose up                        # http://localhost:8000
```

One container serves the whole app: the API and the built frontend at `/`. The compose file
reserves one GPU, publishes port 8000, runs as your user (`UID`/`GID`, default 1000) and
bind-mounts two host folders:

| Host (override with) | Container | What |
|---|---|---|
| `~/.cache/img2print/models` (`HOST_MODEL_DIR`) | `/models` = `IMG2PRINT_MODEL_DIR` | weights cache |
| `./outputs` (`HOST_OUTPUT_DIR`) | `/outputs` = `IMG2PRINT_OUTPUT_DIR` | saved runs |

GPU tests run inside the container too:
`docker compose run --rm img2print pytest -m gpu tests/integration/test_api_gpu.py`.

### uv (development)

Also needs the CUDA 13.0 toolkit at `/usr/local/cuda-13.0`, gcc ≤ 13, the sparsehash headers
(`sudo apt install libsparsehash-dev`), [uv](https://docs.astral.sh/uv/) and Node 20.

```bash
git clone --recurse-submodules https://github.com/twpkevin06222/2d-to-plastic.git
cd 2d-to-plastic
UV_CONCURRENT_BUILDS=1 make install      # uv sync; the first run builds 6 packages (~17 min)
uv run python scripts/check_env.py       # must report Python 3.12, CUDA 13.0 and your GPU
uv run python scripts/download_models.py
cd frontend && npm install && npm run build && cd ..
make dev                                 # http://localhost:8000 (API + built frontend)
```

For frontend work, `cd frontend && npm run dev` serves it with hot reload on
http://localhost:5173 and proxies `/api` to port 8000.

## Configuration

All settings are environment variables prefixed `IMG2PRINT_` ([src/img2print/config.py](src/img2print/config.py)).

| Variable | Default | What |
|---|---|---|
| `IMG2PRINT_MODEL_DIR` | `~/.cache/img2print/models` | weights (`/models` in Docker) |
| `IMG2PRINT_OUTPUT_DIR` | `./outputs` | where saved runs go (`/outputs` in Docker) |
| `IMG2PRINT_SAVE_OUTPUTS` | `0` | save every request's inputs and outputs, not only those that ask |
| `IMG2PRINT_PRELOAD` | empty | stages whose models load at startup: `segment`, `generate`, `parts` |
| `IMG2PRINT_VRAM_BUDGET_GB` | `28` | models stay loaded until the next one would exceed this |
| `IMG2PRINT_MAX_UPLOAD_MB` | `25` | largest accepted upload |
| `IMG2PRINT_CONSISTENCY_OK` | `0.85` | view check: IoU at or above this is "ok" |
| `IMG2PRINT_CONSISTENCY_CHECK` | `0.70` | view check: IoU at or above this (and below ok) is "check", below is "bad" |
| `IMG2PRINT_LOG_FORMAT` | `json` | `json` (one object per line) or `text` |
| `IMG2PRINT_LOG_LEVEL` | `INFO` | |

`IMG2PRINT_PRELOAD=segment,generate` loads SAM 3, BiRefNet and Direct3D-S2 before the server
accepts requests, as far as they fit the VRAM budget together; a model that does not fit is
skipped (logged) and loads on first use instead. With the default budget, `segment` (9.2 GB)
and `generate` (22.8 GB) do not both fit, so `generate` is skipped. `generate` preloads
Direct3D-S2 only; Hunyuan3D-2mv (~5 GB) loads on its first multi-view run.

Logs are JSON lines. Every line written while handling a request carries its `request_id` (the
client's `X-Request-ID` header, else a generated one, echoed in the response). Each request
logs one `request` line (method, path, status, ms) and each stage one `stage` line (seconds,
and for GPU stages `peak_vram_gb`).

## Stateless design and the output folder

The server keeps no state between requests: no database, no sessions, no job queue. Every
endpoint takes all its inputs in the request (an image or GLB upload plus a JSON `options`
field) and returns all its outputs in the response. The browser holds the intermediate files
(cutout, meshes, part colours) and sends them to the next stage, so any stage can be re-run
on its own, and later stages are marked stale until you run them again. The only state in
the server process is the loaded model weights, the GPU lock and the configuration. GPU
stages run one at a time; a second request queues and its stream reports "waiting for GPU".

Saving is optional and write-only. With **Save outputs to server folder** on (or
`IMG2PRINT_SAVE_OUTPUTS=1`), each stage writes its inputs, outputs and options to
`IMG2PRINT_OUTPUT_DIR/<run_id>/`, named by stage (`generate_mesh.glb`,
`postprocess_print.glb`, `export_model.3mf`, ...). Per-view files (segment, mask edits,
preprocess and each view's generate input) go under `views/<view>/`, e.g.
`views/front/segment_cutout.png`; a multi-view run adds the view check
(`generate_consistency.json` and one overlay per view). The UI keeps one `run_id` per object,
all its views included, and starts a new one when a new photo replaces them, so a whole run
lands in one folder; it shows where it went. The server never reads that folder back.

## Known limitations

- **Geometry only.** Both generators make shape, not colour or texture. Colours come from
  the parts you choose: each part gets one filament.
- **Part boundaries follow the mesh triangles.** Parts are sets of whole faces, closed into
  separate volumes; a boundary cannot cut through a triangle, so on coarse meshes it is jagged.
  Parts that do not close into a valid solid are merged into a neighbour.
- **Bambu-specific 3MF.** The default export writes Bambu Studio's own project metadata
  (filaments, per-part extruders), derived from a Bambu Studio 2.x reference file; other
  slicers should use the plain 3MF or STL export. Parts are centred for an H2S bed
  (340 × 320 mm); the UI draws a 256 × 256 mm plate for scale.
- **Generated meshes vary.** The result depends on the cutout and the seed; thin features
  (handles, ears) may come out too thin to print, which the printability report flags.
- **Fur, hair and odd viewpoints.** Soft fur edges grow thin, flaky sheets. **Hard edge** in
  Segment prevents that and is on by default in the UI; the API (`hard_edge`) and
  `run_stage.py` (`--hard-edge`) default to off. With one photo, a head turned towards the
  camera, or a photo from above, can come out facing the wrong way: shoot from the side at eye
  level, try a few seeds, or add a side view.
- **Multi-view needs matching photos.** The views must show the same object in the same pose,
  at roughly eye level and a quarter turn apart. A side view does not always win over the
  model's own guess: check the view check's verdicts.
- **One GPU, one user.** No authentication; do not expose port 8000 beyond your machine.
- **Licences.** P3-SAM and PartField are non-commercial (see below), so the parts stage is too.
  Hunyuan3D-2mv, like P3-SAM, is not licensed in the EU, UK or South Korea.

## Model licences

Not legal advice; read each licence before shipping anything. Details and sources in
[docs/compat.md](docs/compat.md#licences).

| Model | Used for | Code | Weights | Notes |
|---|---|---|---|---|
| SAM 3 | segment | SAM License | SAM License (gated on HF) | Commercial use allowed; bans ITAR / military / weapons uses. |
| BiRefNet HR-matting | segment | MIT | MIT | |
| Direct3D-S2 v1.1 | generate | MIT | MIT | Image encoder DINOv2 ViT-L/14-reg: Apache-2.0. |
| Hunyuan3D-2mv | generate (2 – 4 views) | Tencent Hunyuan 3D 2.0 Community License | same | **Not valid in the EU, UK or South Korea.** Commercial use allowed under 1 M monthly users; outputs must not be used to improve other AI models; distribution needs the NOTICE text. DINOv2-giant encoder is inside the checkpoint. |
| P3-SAM | parts | Tencent Hunyuan 3D-Part Community License | same | **Not valid in the EU, UK or South Korea.** Contains Sonata weights under **CC-BY-NC 4.0**: treat as non-commercial. |
| PartField | parts (fixed count) | NVIDIA License | NVIDIA License | **Non-commercial research / education only.** |
| Marigold-IID lighting v1.1 | preprocess (model mode, optional) | Apache-2.0 | CreativeML OpenRAIL++-M | Use-based restrictions (OpenRAIL); fine-tuned from Stable Diffusion 2. |

## Development

| Command | What it does |
|---|---|
| `make install` | `uv sync` |
| `make models` | download and verify the model weights |
| `make dev` | API with reload on http://localhost:8000 |
| `make test` | fast tests (`pytest -m "not gpu"`) |
| `make test-gpu` | GPU integration tests: local only, they need the GPU and the weights |
| `make lint` | `ruff check`, `ruff format --check`, `mypy src` |
| `make fmt` | auto-fix lint and format |
| `cd frontend && npm test` / `npm run lint` / `npm run build` | frontend tests, lint, build |

CI (GitHub Actions) runs lint, mypy and the fast tests on the core dependencies, and the
frontend's lint, tests and build. It cannot run the GPU tests: run `make test-gpu` (or the
Docker command above) before merging changes to stages or adapters.

Run one model end to end on the test fixtures, e.g. `uv run python -m scripts.spike.sam3`
(`sam3`, `birefnet`, `direct3d_s2`, `hunyuan3d_2mv`, `marigold_iid`, `p3sam`, `partfield`).
Run them as modules, not as files.

```
src/img2print/   api/ (FastAPI), core/ (GPU lock, model manager, logs), stages/, mesh/, adapters/
frontend/        React + Vite + react-three-fiber UI
third_party/     model repos as pinned git submodules (never edited)
scripts/         download_models.py, check_env.py, run_stage.py, readme_visuals.py, spike/
tests/           unit/, integration/ (GPU), fixtures/ (photos, cutouts, meshes)
docs/            compat.md (versions, install notes, licences), 3mf-notes.md
```

## Licence

Copyright (c) 2026 twpkevin06222.

This repository's own code and documentation are licensed under
[Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/);
the full text is in [LICENSE](LICENSE). You may share and adapt it with attribution, for
non-commercial purposes only.

The licence does not cover `third_party/` (git submodules) or the model weights: those keep
their own terms (table above). The fixture photos are public domain / CC0
([sources](tests/fixtures/images/LICENSES.md)).
