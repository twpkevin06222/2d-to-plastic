"""Shared helpers for the spike scripts.

Run them as modules, `uv run python -m scripts.spike.<model>`: as a plain script,
scripts/spike/sam3.py would shadow the sam3 package."""

import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = ROOT / "third_party"
IMAGES = ROOT / "tests/fixtures/images"
CUTOUTS = ROOT / "tests/fixtures/cutouts"
MESHES = ROOT / "tests/fixtures/meshes"
MODEL_DIR = Path(os.environ.get("IMG2PRINT_MODEL_DIR", "~/.cache/img2print/models")).expanduser()
OUT = ROOT / "outputs/spike"


@contextmanager
def measure(results: dict, key: str) -> Iterator[None]:
    """Record wall time and peak allocated VRAM of the block into results[key]."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    yield
    torch.cuda.synchronize()
    results[key] = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    }
    print(f"[{key}] {results[key]}", flush=True)


def out_dir(model: str) -> Path:
    d = OUT / model
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_results(model: str, results: dict) -> None:
    path = out_dir(model) / "results.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"results -> {path}")


def add_path(p: Path) -> None:
    sys.path.insert(0, str(p))
