"""Download every model's weights to IMG2PRINT_MODEL_DIR and verify them against models.lock.json.

uv run python scripts/download_models.py            # fetch what is missing or wrong, verify all
uv run python scripts/download_models.py --check    # verify only, download nothing

Files that already match their SHA-256 are skipped, so a rerun is cheap. SAM 3 is gated on
Hugging Face: request access to facebook/sam3, then `hf auth login` or set HF_TOKEN.
"""

import argparse
import hashlib
import io
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from img2print.config import get_settings

LOCK = Path(__file__).resolve().parents[1] / "models.lock.json"
CHUNK = 8 * 2**20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def tree_sha256(root: Path) -> str:
    """Hash of every file's relative path and content; independent of archive metadata, and of
    the __pycache__ folders Python writes once torch.hub has imported the code."""
    h = hashlib.sha256()
    files = (x for x in root.rglob("*") if x.is_file() and "__pycache__" not in x.parts)
    for p in sorted(files):
        h.update(f"{p.relative_to(root).as_posix()}\0{sha256(p)}\n".encode())
    return h.hexdigest()


def verified(path: Path, expected: str) -> bool:
    return path.is_file() and sha256(path) == expected


def fail(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def fetch_hf(entry: dict, root: Path, check: bool) -> list[str]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    bad = []
    for name, digest in entry["files"].items():
        dest = root / entry["dir"] / name
        if verified(dest, digest):
            continue
        if check:
            bad.append(str(dest))
            continue
        print(f"downloading {entry['repo']}/{name}@{entry['revision'][:8]}", flush=True)
        try:
            hf_hub_download(
                entry["repo"], name, revision=entry["revision"], local_dir=root / entry["dir"]
            )
        except GatedRepoError:
            fail(
                f"{entry['repo']} is gated: request access on huggingface.co, then `hf auth login`"
            )
        if not verified(dest, digest):
            dest.unlink(missing_ok=True)
            fail(f"{dest}: SHA-256 does not match models.lock.json; deleted")
    return bad


def fetch_url(url: str, dest: Path) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as r, part.open("wb") as f:
        shutil.copyfileobj(r, f, CHUNK)
    part.replace(dest)


def fetch_torch_hub(hub: dict, root: Path, check: bool) -> list[str]:
    """DINOv2 code at a pinned commit, in the layout torch.hub.load looks for, plus its weights."""
    hub_dir = root / "torch/hub"
    bad = []
    code = hub["code"]
    code_dir = hub_dir / code["dir"]
    if not (code_dir.is_dir() and tree_sha256(code_dir) == code["tree_sha256"]):
        if check:
            bad.append(str(code_dir))
        else:
            url = f"https://github.com/{code['repo']}/archive/{code['commit']}.zip"
            print(f"downloading {url}", flush=True)
            with urllib.request.urlopen(url) as r, tempfile.TemporaryDirectory() as tmp:
                zipfile.ZipFile(io.BytesIO(r.read())).extractall(tmp)
                (top,) = Path(tmp).iterdir()  # <repo>-<commit>/
                if tree_sha256(top) != code["tree_sha256"]:
                    fail(f"{code['repo']}@{code['commit'][:8]}: tree hash does not match the lock")
                shutil.rmtree(code_dir, ignore_errors=True)
                code_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(top), code_dir)
            trusted = hub_dir / "trusted_list"  # else torch.hub asks before running the repo's code
            owner_repo = code["repo"].replace("/", "_")
            if owner_repo not in (trusted.read_text().split() if trusted.exists() else []):
                with trusted.open("a") as f:
                    f.write(owner_repo + "\n")
    w = hub["weights"]
    dest = hub_dir / "checkpoints" / w["file"]
    if not verified(dest, w["sha256"]):
        if check:
            bad.append(str(dest))
        else:
            print(f"downloading {w['url']}", flush=True)
            fetch_url(w["url"], dest)
            if not verified(dest, w["sha256"]):
                dest.unlink()
                fail(f"{dest}: SHA-256 does not match models.lock.json; deleted")
    return bad


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--check", action="store_true", help="verify only; exit 1 if anything is missing or wrong"
    )
    args = p.parse_args()
    lock = json.loads(LOCK.read_text())
    root = get_settings().model_dir
    root.mkdir(parents=True, exist_ok=True)
    bad = [f for e in lock["huggingface"] for f in fetch_hf(e, root, args.check)]
    bad += fetch_torch_hub(lock["torch_hub"], root, args.check)
    if bad:
        fail("missing or not matching models.lock.json:\n  " + "\n  ".join(bad))
    print(f"all models verified in {root}")


if __name__ == "__main__":
    main()
