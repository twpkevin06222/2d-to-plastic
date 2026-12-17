# Compatibility: Python 3.12 + CUDA 13.0 + RTX 5090 (sm_120)

Feasibility spike, 2026-12-16. Machine: Ubuntu 24.04, driver 595.71.05, nvcc 13.0.88, gcc 13.3,
Python 3.12.16, torch 2.14.1+cu130 (triton 3.8.0), RTX 5090 32 GB.

All five models run in the one project venv. Nothing downgrades Python, CUDA or torch, and no
file in `third_party/` is edited (no `.patch` files were needed: every fix is a build flag or a
shim in the spike script, listed below).

How the numbers were taken:

- **Peak VRAM** is `torch.cuda.max_memory_allocated()` over the call, after a reset. It is the
  allocator peak; `nvidia-smi` shows more (the caching allocator's reserved memory and the CUDA
  context; not measured).
- **Time** is wall clock around the call, after model load, with `torch.cuda.synchronize()`.
  The first call of a process is slower (cuDNN/Triton warm-up); both are given where they differ.
- Inputs: the three photos in `tests/fixtures/images/` (512 px), their cutouts
  `tests/fixtures/cutouts/`, and 20k-face meshes generated from them `tests/fixtures/meshes/`.
- Raw results: `outputs/spike/<model>/results.json`, written by `scripts/spike/<model>.py`.

## Summary

| Model | Code commit | Status | Peak VRAM | Time | Licence (code / weights) |
|---|---|---|---|---|---|
| SAM 3 | `facebookresearch/sam3@a922b94` | ✅ | 4.2 GB | 0.06 s / image (text), < 0.01 s (point) | SAM License / SAM License |
| BiRefNet_HR-matting | `ZhengPeng7/BiRefNet@0dcc783`, HF `5d6b6f8` | ✅ | 5.0 GB | 0.14 s / image at 2048² (fp16) | MIT / MIT |
| Direct3D-S2 v1.1, 512 | `DreamTechAI/Direct3D-S2@a1cf235` | ✅ | 19.8 – 22.7 GB | 22 – 23 s (38 s first call) | MIT / MIT (+ DINOv2: Apache-2.0) |
| Direct3D-S2 v1.1, 1024 | same | ✅ | 19.8 – 22.7 GB | 64 – 130 s | same |
| Hunyuan3D-2mv (shape), 3 views | `Tencent-Hunyuan/Hunyuan3D-2@f8db630`, HF `3a761b5` | ✅ | 5.5 – 6.6 GB | 11 – 40 s | Tencent Hunyuan 3D 2.0 Community / same (**not EU, UK, South Korea**) |
| P3-SAM | `Tencent-Hunyuan/Hunyuan3D-Part@e96be06` | ⚠️ | 12.3 GB (`prompt_bs=8`) | 8 – 10 s / 20k-face mesh | Tencent Hunyuan 3D-Part Community / same, **+ Sonata CC-BY-NC 4.0** |
| PartField | `nv-tlabs/PartField@373025d` | ⚠️ | 2.6 GB (20k faces), 10.9 GB (100k) | ~2.3 s / mesh features + ~2.2 s / mesh clustering (CPU) | NVIDIA License (**non-commercial**) / same |
| Marigold-IID lighting v1.1 (optional) | diffusers 0.43.0 `MarigoldIntrinsicsPipeline`, HF `08c3930` | ✅ | 3.8 GB | 0.2 – 0.3 s / cutout (0.7 s first call) | Apache-2.0 / CreativeML OpenRAIL++-M |

⚠️ means it runs on this stack, but with a caveat that needs a decision:

- **P3-SAM**: the repo's default `prompt_bs=32` needs ~47 GB and OOMs on 32 GB; runs at 8
  (12.3 GB) or 16 (23.9 GB) with the same time. spconv comes from the CUDA 12.6 wheel (no
  CUDA 13 build exists; verified correct on sm_120, see below).
- **PartField**: OOMs above ~200k faces at its default `n_point_per_face=1000` (300k faces
  OOMs). The checkpoint must be loaded with full pickle (`weights_only=False`).
- Both part models carry **non-commercial / territorial licence terms** (see Licences).

Resolution of Direct3D-S2: 512 and 1024 reached the same allocated peak per object in these runs
(the README's "24 GB for 1024" is probably reserved memory); 1024 costs ~3x the time and yields
~4x the faces (2.8 – 12.9 M).

## Licences

Not legal advice; read each licence before shipping anything.

| Model | Code | Weights | Notes |
|---|---|---|---|
| SAM 3 | SAM License (Meta, 2025-11-19) | SAM License; gated on HF (access request) | Commercial use allowed. Bans ITAR / military / weapons uses; licence ends if you sue Meta over SAM IP. |
| BiRefNet | MIT | MIT (`ZhengPeng7/BiRefNet_HR-matting`) | Author states the weights are commercially usable despite non-commercial training sets. Avoid `briaai/RMBG-2.0` (BiRefNet fine-tune, CC-BY-NC). |
| Direct3D-S2 | MIT | MIT (`wushuang98/Direct3D-S2`) | Its image encoder DINOv2 ViT-L/14-reg is fetched by `torch.hub` (Apache-2.0). |
| Hunyuan3D-2mv | Tencent Hunyuan 3D 2.0 Community License (repo `LICENSE`; some file headers still say "Non-Commercial") | same (`tencent/Hunyuan3D-2mv`, `LICENSE` + `NOTICE` in the weights folder) | **Does not apply in the EU, UK or South Korea** (use there is unlicensed). Commercial use allowed below 1 M monthly active users. Distribution needs the licence + the NOTICE text; an end-user service must name its real provider and state Tencent does not endorse it; outputs must not be used to improve other AI models; Acceptable Use Policy applies. Its DINOv2-giant encoder ships inside the checkpoint. |
| P3-SAM | Tencent Hunyuan 3D-Part Community License | same (`tencent/Hunyuan3D-Part`) | **Does not apply in the EU, UK or South Korea.** Distribution needs the licence + NOTICE text; must not imply Tencent endorsement. The checkpoint contains the full Sonata backbone (453 `sonata.*` tensors), fine-tuned from Sonata weights that are **CC-BY-NC 4.0**, so treat P3-SAM as non-commercial. Sonata code is Apache-2.0. |
| PartField | NVIDIA License | NVIDIA License (`mikaelaangel/partfield-ckpt`, linked from the official README) | **Non-commercial research/education only.** The PartNet-trained model is not released. |
| Marigold-IID | Apache-2.0 (diffusers pipeline and `prs-eth/Marigold`) | CreativeML OpenRAIL++-M (`prs-eth/marigold-iid-lighting-v1-1`, per its model card) | Commercial use allowed, with the OpenRAIL use-based restrictions (attachment A), which must be passed on to users. Fine-tuned from Stable Diffusion 2 (same licence family). |

Fixture images: public domain / CC0, sources in `tests/fixtures/images/LICENSES.md`.

## Reproduce

System prerequisites (not installable by uv):

- CUDA toolkit 13.0 at `/usr/local/cuda-13.0` (the builds set `CUDA_HOME` to it), gcc ≤ 13.
- sparsehash headers for torchsparse: `sudo apt install libsparsehash-dev`.
  Without root: `apt-get download libsparsehash-dev && dpkg -x libsparsehash-dev_*.deb
  ~/.cache/img2print/sysdeps/sparsehash` and run the first `uv sync` with
  `CPLUS_INCLUDE_PATH=~/.cache/img2print/sysdeps/sparsehash/usr/include` (this spike did that).
- Hugging Face login with access granted to `facebook/sam3` (`hf auth login`).

```bash
git submodule update --init
UV_CONCURRENT_BUILDS=1 uv sync    # first run builds 6 packages from source, 17 min on 20 cores

# All of the downloads below, verified against models.lock.json (SHA-256 per file):
#   uv run python scripts/download_models.py
M=${IMG2PRINT_MODEL_DIR:-~/.cache/img2print/models}
hf download facebook/sam3 sam3.pt config.json --revision 3c879f39826c281e95690f02c7821c4de09afae7 --local-dir $M/sam3
hf download ZhengPeng7/BiRefNet_HR-matting --revision 5d6b6f8adcb5b417c871b1d84ceaae9871355b7f --local-dir $M/BiRefNet_HR-matting
hf download wushuang98/Direct3D-S2 --include "direct3d-s2-v-1-1/*" --revision 5289882b0f22e7ba377ddd4e82bd378eb82deb89 --local-dir $M/Direct3D-S2
hf download tencent/Hunyuan3D-2mv --include "hunyuan3d-dit-v2-mv/config.yaml" "hunyuan3d-dit-v2-mv/model.fp16.safetensors" LICENSE NOTICE --revision 3a761b539b29fe4ff64714813aa9560fd66f5de0 --local-dir $M/Hunyuan3D-2mv
hf download tencent/Hunyuan3D-Part p3sam/p3sam.safetensors p3sam/config.json LICENSE.txt NOTICE.txt --revision 677174466c53571e8bacd5050dff5948734a1a4d --local-dir $M/Hunyuan3D-Part
hf download facebook/sonata sonata.pth --revision df99897472c09f91ba9288da0a034aacffc0b010 --local-dir $M/sonata
hf download mikaelaangel/partfield-ckpt --revision 90b9b1e08b6a12fdcb6ee26b4854a26235e1765f --local-dir $M/partfield
# DINOv2 (Direct3D-S2) is fetched by torch.hub into ~/.cache/torch/hub on first run (1.2 GB).

# Run as modules, not as files: scripts/spike/sam3.py would shadow the sam3 package.
uv run python -m scripts.spike.sam3
uv run python -m scripts.spike.birefnet      # also rewrites tests/fixtures/cutouts/
uv run python -m scripts.spike.direct3d_s2   # reads cutouts, rewrites tests/fixtures/meshes/
uv run python -m scripts.spike.p3sam         # reads meshes
uv run python -m scripts.spike.partfield     # reads meshes
uv run python -m scripts.spike.marigold_iid [extra cutout.png ...]   # reads cutouts
uv run python -m scripts.spike.hunyuan3d_2mv [--quick]   # the repo's sample views + convention test
```

Weights total 17.6 GB (+1.2 GB DINOv2), of which Marigold-IID (optional) 2.5 GB and
Hunyuan3D-2mv 4.9 GB.

## Source-built packages

No wheel exists for cp312 + torch 2.14 + cu130 for any of these (PyG publishes only `pyg_lib`
for torch 2.14; flash-attn's newest release wheel targets torch 2.9). All are built by `uv sync`
from the settings in `pyproject.toml`: `[tool.uv.extra-build-dependencies]` pins the build's torch
to the runtime one (`match-runtime`), `[tool.uv.extra-build-variables]` sets
`TORCH_CUDA_ARCH_LIST="12.0"` and `MAX_JOBS`, and `[[tool.uv.dependency-metadata]]` declares the
static metadata `match-runtime` needs (git and setup.py-only sources do not provide it).

| Package | Version / source | Build notes |
|---|---|---|
| flash-attn | 2.8.4, git `Dao-AILab/flash-attention@b4a674a` | Release 2.8.3.post2 fails: it compiles with `-std=c++17`, and torch ≥ 2.13 headers need C++20 (`std::strong_ordering`). Fixed upstream in `edb5c76` (unreleased), so pinned to main. `FLASH_ATTN_CUDA_ARCHS=120` builds sm_120 only; `MAX_JOBS=6 NVCC_THREADS=2` stays under ~40 GB RAM. The git clone pulls ROCm's composable_kernel twice (~1.7 GB, ~20 min on slow links). |
| torchsparse | 2.1.0, git `mit-han-lab/torchsparse@385f5ce` | Its setup.py passes `nvcc -std=c++17`; `NVCC_APPEND_FLAGS=-std=c++20` overrides it (nvcc keeps the last `-std`, with a warning). Needs sparsehash headers. `FORCE_CUDA=1`. |
| torch-scatter | 2.1.2 (PyPI sdist) | Builds as is; `FORCE_CUDA=1`. |
| udf-ext | Direct3D-S2's `third_party/voxelize` (path source) | Builds as is. |
| mesh2sdf | 1.1.0 (sdist) | Builds as is (CPU). |
| fpsample | 1.0.2 (sdist) | Builds as is (CPU). |

Smoke checks after the build, all on sm_120: flash-attn `flash_attn_varlen_func` vs PyTorch SDPA,
max error 7.8e-3 in bf16; `torch_scatter.scatter_mean` vs `index_reduce`, 4.5e-8; torchsparse
`Conv3d` forward runs.

**spconv** (P3-SAM's Sonata backbone): no CUDA 13 build exists (latest release 2.3.8, Dec 2024;
source builds need cumm + `CUDA_STANDARD 17` edits, per spconv issues #746, #765). The
`spconv-cu126==2.3.8` / `cumm-cu126==0.7.11` wheels install alongside torch cu130 without
pulling any CUDA 12 runtime package, and work on sm_120: a `SubMConv3d` matched a dense
`conv3d` reference to 3.8e-4 (TF32), and forward, backward and fp16 autocast run. Decision
needed only if this wheel ever breaks: build spconv from source or try `spconv-triton`.

## Environment pins forced by the models

| Pin | Why |
|---|---|
| `numpy==1.26.4` (via `sam3`'s `numpy>=1.26,<2`) | sam3 declares `numpy<2`. scipy resolves to 1.17.1. Every other model works on numpy 1.26. |
| `setuptools<81` (80.10.2) | `sam3.model_builder` does `import pkg_resources`, removed in setuptools 81. Also provides the `distutils` shim PartField imports (`from distutils.util import strtobool`). |
| `pycocotools` | Imported by `sam3.model_builder`, but only listed in sam3's dev extras. |
| `diffusers` | Direct3D-S2's config instantiates `diffusers.schedulers.FlowMatchEulerDiscreteScheduler` by name; `requirements.txt` lists it but no import does. |
| `utils3d@9a4eb15` | Direct3D-S2 uses the pre-1.0 API (`utils3d.torch.RastContext`); same pin as TRELLIS. |

Dropped from upstream requirements: Direct3D-S2's `transformers==4.40.2` (only used by its
internal BiRefNet, which an RGBA input skips; transformers 5.27.1 works for BiRefNet) and
`triton==3.1.0` (its Triton kernels run on triton 3.8.0 unchanged).

## Per-model notes

### SAM 3

- Install: path source `third_party/sam3` (editable), plus the pins above. No CUDA extension.
  The optional `flash-attn-3` / `cc_torch` speedups in its README were not tried.
- Load: `build_sam3_image_model(checkpoint_path=..., load_from_HF=False,
  enable_inst_interactivity=True)`; the last flag adds the SAM 1-style point/box predictor.
- **Input**: PIL RGB image of any size; resized internally to 1008×1008. Text prompt via
  `Sam3Processor.set_text_prompt`; points/boxes via `model.predict_inst(state, point_coords,
  point_labels, box, multimask_output)` in original-image pixel coordinates. Ran under bf16
  autocast.
- **Output**: text: `masks` (N, 1, H, W) bool at original size, `boxes` (N, 4) xyxy pixels,
  `scores` (N,), with N above `confidence_threshold=0.5`. Points: numpy masks (3, H, W), scores.
- Results: text found each object once (scores 0.93 – 0.97) with clean masks. A point at the box
  centre gives the part under it: on the toy car it selected the "1" decal (IoU 0.05 with the
  whole car), on the mug and duck the whole object (IoU 0.99 / 0.96). The segment stage should
  use text, or a point plus "largest of the multimask outputs", for whole objects.
- Load 5.4 s, 3.5 GB. First text call 0.46 s, then 0.06 s.
- Adapter quirks (`adapters/sam3.py`): `build_sam3_image_model` moves the model to the GPU only
  for the literal device `"cuda"` (not `"cuda:0"`); and with `enable_inst_interactivity=True`
  the tracking predictor enters bf16 autocast in `__init__` and never exits, which broke the
  fp16 BiRefNet run later in the same thread. The adapter loads inside
  `torch.autocast("cuda", enabled=False)` to restore the state.
- Segment stage finding: SAM 3 leaves the mug's coffee surface as a hole in the mask and cuts the
  duck's playing card as a notch; the BiRefNet matte has both. So the stage fills mask holes the
  matte calls foreground (mean > 0.5) and mattes a band of 5 % of the object size around the edge.

### BiRefNet (HR-matting)

- Install: nothing beyond `transformers`, `timm`, `kornia`, `einops`. The model code is
  `birefnet.py` from the HF model repo, run with `trust_remote_code=True`, so the HF revision
  above pins the code, not the git submodule (kept for reference: README, training code).
- Chosen over BiRefNet-V2: V2 (Dec 2026, MIT + DINOv3 licence) has DIS/COD/HRSOD weights only;
  its author says the v1 general-use weights "remain the ones to use in applications".
  `BiRefNet_HR-matting` is the v1 general matting model trained at 2048², which fits alpha
  refinement.
- **Input**: RGB, resized to 2048×2048, ImageNet mean/std, fp16. **Output**: logits
  (1, 1, 2048, 2048); `sigmoid` gives alpha, resized back to the photo.
- **Pipeline finding**: on a busy background (rubber duck on a shiny grate) the matte has faint
  alpha (up to 0.39) far from the object. Direct3D-S2 crops at `alpha > 0`, so the duck became
  small in frame and the mesh grew a large ground plate. Zeroing alpha < 0.1 fixed it; the
  segment stage should gate the matte with the (dilated) SAM 3 mask.
- 0.14 s per image (0.5 s first call), 5.0 GB; load 1.1 s.

### Direct3D-S2

- Install: the repo is **not pip-installable**: `direct3d_s2/` has no top-level `__init__.py`,
  so `find_packages()` finds nothing and `pip install -e .` installs an empty package (upstream
  works only because they run from the repo root). Put `third_party/Direct3D-S2` on `sys.path`.
  CUDA deps: torchsparse (default sparse backend), flash-attn (spatial sparse attention),
  `udf_ext`. Not needed at `remesh=False` (default): nvdiffrast (used by `utils3d`'s rasteriser
  in `postprocess_mesh`). `xformers`, `spconv`, `vox2seq` are optional backends, not installed.
- Weights: v1.1 subfolder, 4.2 GB (dense 1.5, sparse 512 1.1, sparse 1024 1.1, two refiners
  0.27 each). `pipe.to("cuda")` keeps all five resident: 6.25 GB after load (12.6 s).
  DINOv2 comes from `torch.hub.load("facebookresearch/dinov2", ...)`, which runs **unpinned code
  from GitHub main**; the adapter should pin or vendor it.
- **Input**: RGBA image (if RGB, it runs its own BiRefNet first). Preprocess: crop to the
  `alpha > 0` bounding box (no margin), composite onto **white**, resize to 518×518, DINOv2
  ViT-L/14-reg features.
- **Output**: `trimesh.Trimesh`, watertight, centred, longest side ≈ 1.9 units (normalised
  [-1, 1]; no real-world scale), up axis +Y (matches glTF). 512: 0.7 – 3.2 M faces;
  1024: 2.8 – 12.9 M faces. Far above the 1 M `max_faces` the generate stage must decimate to.
- Defaults: 50 dense steps + 30 sparse-512 steps + (1024 only) 15 sparse-1024 steps, CFG 7.0.
  Seed through `generator=torch.Generator("cuda").manual_seed(seed)`.
- Times above; the first generation of a process is ~15 s slower (warm-up; likely the Triton
  JIT of the sparse attention kernels).

#### Generate stage runs (`stages/generate.py`, 2026-12-16)

Input: the segment stage's cutouts (`outputs/segment/<name>/cutout.png`, 518 px). Seed 42,
default steps (50 dense / 30 sparse-512 / 15 sparse-1024), CFG 7.0. One process, model loaded
once (13.6 s), runs in the order listed, so only the first run includes the warm-up. Time is
`pipe(...)` alone; decimation to 1 M faces (pymeshlab quadric) comes on top. Peak VRAM is the
allocator peak including the 6.25 GB of resident weights. All six fit in 32 GB; none OOMed.

| Object | Res | Time | Peak VRAM | Raw faces | Faces after decimation |
|---|---|---|---|---|---|
| mug | 512 | 37.1 s (first call) | 22.61 GB | 3,081,812 | 1,000,000 |
| toy car | 512 | 23.4 s | 20.05 GB | 997,390 | 997,390 (not decimated) |
| rubber duck | 512 | 31.4 s | 21.74 GB | 2,029,738 | 1,000,000 |
| mug | 1024 | 126.6 s | 22.61 GB | 12,193,300 | 1,000,000 |
| toy car | 1024 | 70.9 s | 20.05 GB | 4,104,894 | 1,000,000 |
| rubber duck | 1024 | 96.7 s | 21.74 GB | 8,027,404 | 1,000,000 |

#### Fur and the segment stage's `hard_edge` (2026-12-17)

A dog photo (long fur, three-quarter view from above) gave thin flaky sheets on the chest and
tail. The matted cutout had 5.9 % partially transparent pixels along the fur; Direct3D-S2 reads
them as thin, wispy geometry. Same cutout with edits, 512, Prep at 80 mm tall:

| Cutout | Seed 0: loose pieces / thin walls | Seed 2: loose pieces / thin walls |
|---|---|---|
| as matted | 86 / 16.9 % | 68 / 5.9 % |
| alpha thresholded at 0.5, 3 px opening, largest piece (`hard_edge`) | 5 / 1.8 % | 3 / 0.9 % |
| + shadows lifted (gamma 0.6) | 1 / 1.1 % | 7 / 20.8 % |
| + 5 px median on the colour | 6 / 2.0 % | 3 / 0.5 % |

Loose pieces: connected components of the raw mesh (Prep keeps one). Thin walls: surface
fraction under 0.8 mm. Only the hard edge helped consistently; brightening was erratic and is
not offered. No edit changed the head's direction (it follows the body in every run).
Generation was deterministic: rerunning the original cutout reproduced 86 and 68 exactly.

All six outputs are watertight after decimation, upright along +Y, and match the photo's view.
The 1024 peak equals the 512 peak: the sparse-1024 phase stays below the dense/sparse-512 peak.

### P3-SAM

- Install: path imports only (`P3-SAM`, `P3-SAM/demo`, `XPart/partgen` on `sys.path`; the
  model imports Sonata from `XPart/partgen/models/sonata`). CUDA deps: spconv (cu126 wheel),
  torch-scatter, flash-attn (Sonata uses it by default). Also `addict`, `fpsample`, `numba`,
  `scikit-learn`. The `utils/chamfer3D` CUDA extension is **not** needed: only
  `auto_mask_no_postprocess.py` uses it, and that file calls `importlib.find_loader`, removed
  in Python 3.12, so it does not run on 3.12 anyway. Use `demo/auto_mask.py` (`AutoMask`).
- Shim: `build_P3SAM()` calls `sonata.load("sonata", download_root="/root/sonata")`
  (hard-coded, unwritable). The spike replaces `sonata.load` to read the local `sonata.pth`,
  whose only use is the architecture config: `p3sam.safetensors` overwrites every weight.
  (`load_state_dict(ckpt_path=None)` would also download to a broken path, `'/.cache/p3sam'`.)
- **Input**: `trimesh.Trimesh` (any scale: normalised internally). Defaults: 100k surface
  samples, 400 FPS prompt points, IoU threshold 0.95, mesh cleaning on, seed 42.
- **Output**: `aabb` (P, 2, 3) per part, `face_ids` (F,) int per face (-1 = unlabelled; none
  in these runs), and the cleaned mesh (same faces here).
- Results on the 20k-face fixtures: mug 4 parts, duck 7, toy car 14 – 15 (wheels, steering
  wheel, seat, body). Not bit-for-bit deterministic between runs with the same seed (car: 15
  then 14 parts).
- **VRAM is set by `prompt_bs`, not mesh size**: 8 → 12.3 GB, 16 → 23.9 GB, 32 (default) →
  OOM (asked for ~9.3 GB more at 22 GB used). Same 14 s on a 474k-face demo mesh at 8 or 16.

#### Parts stage findings (`stages/parts.py`, 2026-12-16)

Inputs: the postprocess outputs at 512 (`outputs/postprocess/<name>_512/print.glb`, ~300k
faces). P3-SAM auto, seed 42, `prompt_bs=8`: 15 – 16 s per mesh, including load.

| Mesh | Parts | Notes |
|---|---|---|
| mug | 4 -> 3 | outer shell, **inner wall** (auto-merged into the shell), handle, rim piece |
| toy car | 14 | body, 4 wheels + hubs, steering wheel, column, seat, grille, rear |
| rubber duck | 2 | head, body (the spike's 20k-face mesh gave 7) |

- **Click prompts**: `get_feat` rewrites its point array in place (Sonata's transform
  recentres it, up to 0.53 units here), and the mask head expects prompts in that rewritten
  frame. The adapter snaps each click to its nearest sample and prompts with that sample's
  coordinates after `get_feat`. Normalising clicks separately gave masks that missed the
  click: on 28 test clicks the IoU with the auto part under the click was 0.04; snapped, 0.84
  (26/28 above 0.5) with the best-predicted-IoU mask, 0.89 with the best of the three.
- **Closing parts**: every part of all three meshes closes (`all_watertight`), once
  `meshing_close_holes` runs with `selfintersection=False` (with the check on, 5 – 20 faces
  per part stayed open). But a closed part is not always a valid volume: P3-SAM made the
  mug's **inner wall** a part, and closing an inner surface at its rim gives the cavity,
  inside out (−202 cm³, `is_volume` false); the outer shell part, capped across the opening,
  holds +240 cm³. Small surface patches (decals, a grille) close into thin lens shapes
  (toy car grille 0.47 cm³). The parts JSON reports `is_volume` and `volume_m3` per part and
  `all_volumes` overall. **Decision (2026-12-16): keep separate volumes.** A part that does
  not close into a valid volume is merged into its largest neighbouring part and the parts are
  rebuilt (`meta.auto_merged`); the mug's inner wall merges into its shell (4 -> 3 parts, all
  valid). A perfectly flat patch closes to zero volume, so it is merged too. Curved patches
  that close into slivers stay, flagged in `meta.thin_parts` (volume / area < 1 mm): the
  mug's rim piece and three toy car parts (0.5 - 0.9 mm mean thickness).
- **PartField** (`n_parts` given): toy car into 6 parts in 29 s (subprocess, decimated to 100k
  faces, labels mapped back by nearest centroid); all 6 parts valid volumes.

### PartField

- Install: path import (`third_party/PartField` on `sys.path`). CUDA dep: torch-scatter only
  (`scatter_mean`, `scatter_max`); PVCNN has no custom kernels here. Also `lightning` (2.6.6
  works; README pins 2.2), `h5py`, `yacs`, `plyfile`, `loguru`, `boto3`, `pytz`, `mesh2sdf`,
  `tetgen`, `vtk` (all imported at module level by `dataloader.py`), and `open3d`, `networkx`,
  `matplotlib` for clustering.
- Shims in the spike:
  - The checkpoint pickles its `yacs.CfgNode` config; torch ≥ 2.6's `weights_only` loader
    cannot rebuild it, even with `add_safe_globals` (it is a dict subclass). The spike sets
    `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, which runs pickle code from the file: acceptable only
    for this pinned revision. The adapter should convert it once to safetensors.
  - `run_part_clustering.py` calls `plt.cm.get_cmap`, removed in matplotlib 3.9: the spike
    restores the alias (`matplotlib.colormaps[name].resampled(lut)`).
  - It writes to `./exp_results/` and **skips meshes whose feature file exists**; the spike
    `chdir`s into its output folder and clears it first.
- Runs the repo's two steps: `partfield_inference.py -c configs/final/demo.yaml` (Lightning,
  DDP strategy on one GPU, fp16 mixed) then `run_part_clustering.py --use_agglo True
  --max_num_clusters 20 --option 1 --with_knn True` (README settings for generated meshes).
- **Input**: folder of `.glb`/`.obj` meshes (normalised internally). **Output**: per-face
  features `part_feat_<name>_0.npy`, then per-face labels for every cluster count
  `cluster_out/<name>_0_<k>.npy`, k = 1 – 20: someone must choose k (P3-SAM picks the part
  count itself).
- **VRAM scales with face count** (`n_point_per_face=1000` samples per face): 20k faces
  2.6 GB, 100k faces 10.9 GB, 300k faces OOM, 474k OOM. The parts stage must run on a copy
  decimated to ≤ ~100k faces and transfer labels back, or lower `n_point_per_face`.
- 3 fixture meshes: features 7.0 s (incl. Lightning start-up), clustering 6.7 s on CPU.

### Marigold-IID (preprocess stage, model mode)

Evaluated 2026-12-17 for the preprocess stage's "remove colour, keep shading": an intrinsic
image decomposition whose shading layer replaces the classical estimate.

- Candidates: **Marigold-IID lighting v1.1** (`prs-eth/marigold-iid-lighting-v1-1`: albedo,
  shading, residual) and its appearance variant (albedo, roughness, metallicity: no shading
  layer, so not useful here). **RGB↔X** (Zeng et al., 2024) was not tried: Marigold met the
  need on this stack with no new dependency; check RGB↔X's licence before evaluating it.
- Install: nothing new. `diffusers` 0.43.0 (already a Direct3D-S2 pin) ships
  `MarigoldIntrinsicsPipeline`; it loads the fp16 variant (`variant="fp16"`), 2.5 GB.
  `accelerate` is not installed, so diffusers warns and loads with `low_cpu_mem_usage=False`
  (harmless, 2.7 s).
- **Input**: RGB (the cutout, white under alpha 0), resized internally to 768 on the longest
  side, 4 denoising steps (`default_denoising_steps`), seed 0. **Output**: `prediction`
  (3, H, W, 3) at input size in [0, 1], in target order albedo, shading, residual; all three
  in **linear** space, shading **up to scale** (`model_index.json` `target_properties`). The
  adapter (`adapters/intrinsic.py`) takes the shading's luminance and divides it by its 70th
  percentile inside the alpha, so 1 = lit, as the classical estimate.
- Peak 3.8 GB, 0.21 – 0.31 s per 512 px cutout (0.74 s first call); load 2.7 s, 2.4 GB.
- Results (`outputs/spike/marigold_iid/`): on a brown/white dog the markings disappear almost
  completely and the eyes and nose stay dark (with the stage's dark-feature step); the classical
  mode leaves the brown fur a textured mid grey. On the toy car the model also removes the
  black-on-white "1" decal, which the classical mode keeps (no colour difference, only
  brightness). The model's result is flatter (lower contrast); `shading_gain` / `shading_gamma`
  compensate.
- Optional: `available()` is true only when the weights are in `IMG2PRINT_MODEL_DIR`;
  `/api/models/status` reports it per model and the UI shows the mode only then. It runs under
  the GPU lock; 3.8 GB fits next to SAM 3 + BiRefNet, not next to Direct3D-S2 at its peak (the
  ModelManager evicts it).

### Preprocess stage, classical mode (2026-12-17)

Findings while building `stages/preprocess.py` (CPU, no model):

- Chromaticity alone does not separate dark brown from white fur on the dog: the dark pixels'
  chromaticity is noise. A 7 px median on the colour (at ≤ 512 px) plus Lab L* next to r, g,
  a*, b* (all z-scored) gives two clean clusters. L* in the features can split one colour by
  its shading; the albedo estimate below makes such a split nearly harmless.
- A cluster's 70th-percentile luminance as its albedo leaves a step at colour boundaries when
  the two colours are lit differently (32 % on a sphere lit from the side, brown left half,
  white right half). Each pair of adjacent clusters' albedo ratio is read across their shared
  boundary instead (6 – 14 px off it, at 1024 px, past the mixed pixels), solved in log space
  with the percentiles as a weak prior: step under 1 %, shading correlation 0.99, also under a
  teal light.
- Silhouette scores on the dog are flat (0.36 – 0.40 for k = 2 – 5); auto takes the fewest
  clusters within 0.05 of the best (k = 2 on the dog and the test spheres).
- Dark features (eyes, nose): small blobs below the 10th percentile and an absolute threshold
  that are also 3× darker than the ring around them; specks in dark fur are joined by a 5 px
  closing first, so they count as albedo.
- 0.4 s per 518 px cutout, 1.5 s at 1024 px (k-means at ≤ 512 px, masked bilateral at full size).

### Hunyuan3D-2mv (multi-view shape generation)

Evaluated 2026-12-17 for multi-view generate: a front view plus optional left / back / right
views of the same object in the same pose. Shape only. Machine as above; a separate Docker
process held 12.7 GB of the GPU throughout (allocator peaks below are this process's own).

- **Install**: path import (`third_party/Hunyuan3D-2` on `sys.path`), not `pip install`: its
  `setup.py` pulls gradio, rembg, onnxruntime and fastapi for the demos. Shape generation needs
  no custom CUDA extension (marching cubes is scikit-image; `diso`, `torch_cluster` and
  `sageattention` are optional and not installed). Only new dependency:
  `opencv-python-headless` (4.11). The texture pipeline (`hy3dgen/texgen`, custom rasteriser
  and renderer extensions) was not installed.
- **Attempt 1 failed, fixed in the adapter**: `from_single_file` fails with
  `Missing key(s) in state_dict for SingleImageEncoder: ...attention.q_proj...`. transformers
  5.27 renamed the DINOv2 layers (`attention.attention.query/key/value` →
  `attention.q/k/v_proj`, `attention.output.dense` → `o_proj`) and split the fused SwiGLU
  `mlp.weights_in` into `gate_proj` + `up_proj` (`weights_out` → `down_proj`); the checkpoint
  has the transformers 4 layout. `adapters/hunyuan3d_2mv.load()` loads the safetensors itself,
  converts the keys (first half of `weights_in` = gate, as in the old `silu(x1) * x2`;
  checked against the old layout in `tests/unit/test_hunyuan_adapter.py`) and builds the
  pipeline as `from_single_file` does. No file in `third_party/` is edited.
- **Weights**: `tencent/Hunyuan3D-2mv@3a761b5`, subfolder `hunyuan3d-dit-v2-mv`, one 4.9 GB
  fp16 safetensors holding the DiT, the shape VAE and the DINOv2-giant image encoder: no
  other download. Turbo (`-mv-turbo`, consistency scheduler, ~5 steps) and fast (`-mv-fast`,
  guidance distilled) variants exist on the same repo; **not evaluated** (decision
  2026-12-17: standard model only). The repo's turbo example also turns on FlashVDM, which
  downloads a separate turbo VAE (`tencent/Hunyuan3D-2`, `hunyuan3d-vae-v2-0-turbo`) and reads
  `from_pretrained` kwargs that our local loading does not set.
- Load: 13 – 14 s, 4.8 GB resident.

**View keys and subsets** (`hy3dgen/shapegen/preprocessors.py`, `MVImageProcessorV2`;
`models/conditioner.py`, `DinoImageEncoderMV`): the image argument is a dict with keys
`front`, `left`, `back`, `right` (indices 0 – 3; any other key raises `KeyError`). Any
non-empty subset is accepted: views are sorted by index and each gets a fixed sin-cos view
embedding for its index; nothing requires `front`. Front only, front + back and front + left
all ran (table below). Our API requires `front` anyway (the output frame is defined by it).

**What "left" means**: the camera's position, not the side of the image. The code only says
"front clockwise 90" for `left` (no camera model; the view embedding is an index), so it was
measured:

1. The repo's own sample (`assets/example_mv_images/1`, a character, front / left / back):
   the mesh's silhouette from yaw +90 (camera on +X, our renderer `mesh/render.py`) matches
   the `left` photo (IoU 0.86); from yaw -90 it does not (0.44). In that photo the
   character's own left side faces the camera.
2. Controlled test (`scripts/spike/hunyuan3d_2mv.py`): an L (post at the back, foot pointing
   to the front), whose front and back silhouettes are the same rectangle, so only a side view
   says which way the foot points. Renders of it from our renderer:

   | Views (besides front) | Foot rebuilt pointing (seeds 1, 2, 3) |
   |---|---|
   | `left` = render from yaw +90 | front, ambiguous, ambiguous |
   | `left` = render from yaw -90 | back, back, back |
   | `right` = render from yaw -90 | ambiguous, back, back |
   | `right` = render from yaw +90 | back, back, back |
   | `left` +90 and `right` -90 | ambiguous, ambiguous, front |
   | `left` +90, `back`, `right` -90 | ambiguous, front, front |
   | front only | ambiguous (IoU 0.44 / 0.43) |

   The model prefers this L's foot pointing back; a side view labelled the way that agrees
   with the prior always wins, one that disagrees wins only sometimes. Every row fits
   `left` = camera at yaw +90 and `right` = camera at yaw -90; none fits the opposite. The
   evidence for `right` is weaker than for `left`.
3. A pitcher (handle on +X, spout to the front) is not a test: the front view alone already
   shows the handle side, and both labellings gave the same correct mesh.

So: **`left` = the photographer steps a quarter turn to their right and photographs the
object's own left side** (a dog's left flank); `right` the opposite; `back` half a turn.
Our view names are the pipeline's keys unchanged (`PIPELINE_KEY`), and `VIEW_YAW` is
front 0, left +90, back 180, right -90. Side views do not always override the model's shape
prior (row 1 above): the consistency check is there to catch that.

**Preprocessing** (`MVImageProcessorV2` / `ImageProcessorV2.load_image`), per view,
independently: crop to the alpha's bounding box (`alpha > 0`, from `np.nonzero`), scale so
the longer side is 85 % of a square canvas (`border_ratio` 0.15 from the config), centre it,
composite on **white** by alpha, resize to 512² (cubic), then the encoder resizes and centre
crops to 518 and normalises with ImageNet statistics. It does no background removal (the
example runs rembg only for RGB input); RGBA cutouts are expected. Each view is recentred and
rescaled on its own, so the views' relative scale is lost: framing does not need to match
between photos, and our generate stage passes cutouts through unchanged (no crop of our own,
so nothing is cropped twice). Because the crop starts at `alpha > 0`, faint matte alpha far
from the object shrinks it, as with Direct3D-S2: the segment stage's gating applies.

**Output**: `trimesh.Trimesh`, geometry only (no colour, no UVs; texture is the separate
paint pipeline). Marching cubes on a grid of `octree_resolution`³ inside [-1.01, 1.01]³; +Y
up; **front faces +Z** (the front view's silhouette matches our yaw 0, IoU 0.92), the same
frame as Direct3D-S2's output, so no rotation. Watertight in every run here, a few small
loose pieces (6 on the sample), which postprocess removes.

**Options**: `num_inference_steps` (50), `guidance_scale` (5.0, classifier-free guidance:
two passes per step), `octree_resolution` (384 in `__call__`, 380 in the examples),
`num_chunks` (decoding batch, VRAM vs speed), seed through `generator`. A `callback(step, t,
out)` with `callback_steps=1` fires per diffusion step: the adapter reports progress from it.

#### Runs (the repo's sample 1, front + left + back, seed 12345)

Time is the pipeline call (diffusion + decoding + marching cubes), model loaded, not the
first call. Peak is the allocator peak including the 4.8 GB resident.

| Octree | Steps | Time | Peak VRAM | Faces |
|---|---|---|---|---|
| 256 | 30 | 10.6 s | 5.45 GB | 282k |
| 256 | 50 | 15.0 s | 5.45 GB | 282k |
| 380 | 30 | 18.6 s | 5.70 GB | 622k |
| 380 | 50 | 23.1 s | 5.70 GB | 624k |
| 512 | 30 | 35.7 s | 6.63 GB | 1.13 M |
| 512 | 50 | 40.2 s | 6.63 GB | 1.13 M |

Steps cost ~0.2 s each (CFG doubles the batch); octree resolution sets the decoding time and
the face count (512 is above `GENERATE_MAX_FACES`, so the generate stage decimates it).
Front-only: 17.8 s at 380 / 50.

**Quality**: the 380 / 50 mesh keeps the sample's hair strands, collar, heart pocket, straps
and shoe shapes; the back and both sides match the photos (renders checked by eye).
Silhouette IoU of the mesh against each photo's mask (`stages/consistency.py`, the photo's
own view direction):

| Views given | front | left | back |
|---|---|---|---|
| front | 0.90 | 0.70 | 0.91 |
| front + back | 0.91 | 0.73 | 0.93 |
| front + left | 0.92 | 0.87 | 0.94 |
| front + left + back | 0.92 | 0.86 | 0.93 |

A side view is what fixes the depth profile (0.70 → 0.87 on the left view); the back adds
little for this object. A view's IoU tops out around 0.92 – 0.94 because the photos are
perspective and the renders orthographic.

**VRAM vs Direct3D-S2**: 6.6 GB at most, so it would fit next to SAM 3 + BiRefNet, but not
next to Direct3D-S2 (22.8 GB) within the 28 GB budget. Decision (2026-12-17): the two
generators are never resident together; the generate stage unloads the other one before it
runs (`stages/generate.py`). The ModelManager estimate is 7 GB.

## Consequences for the pipeline design

- The 28 GB `IMG2PRINT_VRAM_BUDGET_GB` default holds one Direct3D-S2 run (≤ 22.8 GB allocated)
  but not Direct3D-S2 plus anything else; the ModelManager must unload it before the part
  models, and vice versa.
- Segment stage: gate the BiRefNet alpha with the SAM 3 mask, and zero faint alpha before
  Direct3D-S2.
- Generate stage: output is normalised (no scale), 1 – 13 M faces; decimate before returning.
  One view → Direct3D-S2, several → Hunyuan3D-2mv (`generator` auto); never both loaded.
  Every view gets the same preprocessing; Hunyuan3D-2mv recentres each view itself.
- Parts stage: run part models on a ≤ 100k-face copy. P3-SAM gives a part count; PartField
  needs a chosen k. Both licences are non-commercial in practice; if commercial use matters,
  neither part model is usable as is.
