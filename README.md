# img2print

> Working name; the package will be renamed when the project name is decided.

A local web tool that turns a photo of an object into a multi-colour, print-ready 3MF for
Bambu Lab printers (Bambu Studio + AMS).

```
photo ─► segment ─► generate ─► postprocess ─► parts ─► export
         SAM 3 +    Direct3D-S2  repair, scale   P3-SAM /   Bambu 3MF,
         BiRefNet   (geometry)   to mm, flat     PartField  one filament
         → cutout                base, report               per part
```

Each stage is a stateless API call: the browser keeps the intermediate files and sends them to
the next stage. Single user, single GPU, runs locally.

**Status:** the pipeline runs end to end in the browser: upload and segment, generate, print
prep, parts and colours, export to Bambu 3MF / 3MF / STL. The API is documented at
http://localhost:8000/docs after `make dev`. Every model runs on the target stack, see
[docs/compat.md](docs/compat.md).

## Requirements

- Linux, NVIDIA GPU with CUDA 13.0 driver support (developed on an RTX 5090, sm_120, 32 GB).
  Direct3D-S2 alone peaks at ~23 GB.
- CUDA toolkit 13.0 at `/usr/local/cuda-13.0`, gcc ≤ 13.
- `sudo apt install libsparsehash-dev` (headers for torchsparse).
- [uv](https://docs.astral.sh/uv/). Python 3.12 is installed by uv.
- A Hugging Face account with access granted to [facebook/sam3](https://huggingface.co/facebook/sam3)
  (`hf auth login`).
- About 12 GB of disk for model weights.

## Setup

```bash
git clone --recurse-submodules https://github.com/twpkevin06222/2d-to-plastic.git
cd 2d-to-plastic
UV_CONCURRENT_BUILDS=1 make install   # uv sync; first run builds CUDA extensions (~17 min)
uv run python scripts/check_env.py    # must report Python 3.12, CUDA 13.0 and your GPU
```

Model weights go to `IMG2PRINT_MODEL_DIR` (default `~/.cache/img2print/models`). The exact,
revision-pinned download commands are in [docs/compat.md](docs/compat.md#reproduce).

## Commands

| Command | What it does |
|---|---|
| `make install` | `uv sync` |
| `make dev` | API with reload on http://localhost:8000 |
| `make test` | fast tests (`pytest -m "not gpu"`) |
| `make test-gpu` | GPU integration tests |
| `make lint` | `ruff check`, `ruff format --check`, `mypy src` |
| `make fmt` | auto-fix lint and format |
| `cd frontend && npm install && npm run dev` | web UI on http://localhost:5173 (proxies `/api` to :8000; run `make dev` too) |
| `cd frontend && npm test` / `npm run lint` / `npm run build` | frontend unit tests, lint, production build |

Run one model end to end on the test fixtures, e.g. `uv run python -m scripts.spike.sam3`
(`sam3`, `birefnet`, `direct3d_s2`, `p3sam`, `partfield`). Run them as modules, not as files.

## Layout

```
src/img2print/   api/ (FastAPI), core/ (GPU lock, model manager), stages/, mesh/, adapters/
third_party/     model repos as pinned git submodules (never edited)
scripts/         check_env.py, spike/ (one script per model)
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
their own terms, summarised in [docs/compat.md](docs/compat.md#licences). In short: SAM 3,
BiRefNet and Direct3D-S2 allow commercial use. **P3-SAM and PartField are non-commercial in
practice**, and P3-SAM's licence does not apply in the EU, UK or South Korea. The fixture
photos are public domain / CC0 ([sources](tests/fixtures/images/LICENSES.md)).
