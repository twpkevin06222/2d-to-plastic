"""Check the runtime: Python 3.12, CUDA 13.0, a working GPU. Exits non-zero on failure."""

import sys

import torch

from img2print.core.gpu import gpu_info


def main() -> int:
    info = gpu_info()
    gpu = info["gpu"]
    print(f"Python:  {info['python']}")
    print(f"torch:   {info['torch']}")
    print(f"CUDA:    {info['cuda']}")
    if gpu:
        print(f"GPU:     {gpu['name']}")
        print(f"Compute: {gpu['compute_capability']}")
        print(f"VRAM:    {gpu['vram_total_gb']} GB")

    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append(f"Python must be 3.12, got {info['python']}")
    if info["cuda"] != "13.0":
        errors.append(f"CUDA must be 13.0, got {info['cuda']}")
    if gpu is None:
        errors.append("no CUDA GPU available")
    else:
        a = torch.randn(1024, 1024, device="cuda")
        err = (a @ torch.eye(1024, device="cuda") - a).abs().max().item()
        torch.cuda.synchronize()
        print(f"Matmul:  ok (max err {err:.2e})" if err < 1e-3 else f"Matmul:  BAD ({err})")
        if err >= 1e-3:
            errors.append(f"GPU matmul wrong, max err {err}")

    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
