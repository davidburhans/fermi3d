# fermi3d — Fermi's photos to 3D models, commercially usable in a game

Turns the photographs in `../fermi` into textured 3D models, using only models whose licences
permit **commercial use of the models themselves** (not merely of their outputs).

## Why this stack

An earlier iteration was built on Depth Pro 2, idol and grog3d. All three are disqualified for
commercial use once their licences are read:

| Model | Licence | Commercial? |
|---|---|---|
| Depth Pro 2 | Apple AMLR | ❌ *"does not include any commercial exploitation, product development or use in any commercial product or service"* |
| idol | Apache-2.0, **but** needs FLUX.2-dev's VAE | ❌ FLUX.2-dev is under BFL's Non-Commercial License |
| grog3d | FAIR Noncommercial Research | ❌ plus its VGGT-Ω dependency is FAIR Noncommercial |

Two mistakes are worth recording, because both cost real time:

1. I asserted a licence problem about DINOv3 mirrors without reading the licence. Meta's DINOv3
   License is royalty-free and explicitly permits redistribution with the licence attached.
2. I picked models by sorting Hugging Face on **downloads**, which measures popularity, not
   recency. That is how TRELLIS.2-4B got recommended over **Pixal3D**, which is built *on*
   TRELLIS.2's backbone and supersedes it (SIGGRAPH 2026).

## The stack

| Stage | Model | Licence | Peak VRAM |
|---|---|---|---|
| Background removal | **BEN3** (and Pixal3D's own `rembg`) | MIT | ~1 GB |
| Metric depth | **`depth-anything/DA3METRIC-LARGE`** | **Apache-2.0** | small (0.35B) |
| Image → textured 3D | **Pixal3D** (`TencentARC/Pixal3D`) | MIT | measured 24 GB peak, or 6.7 GB with `--low_vram` |

DA3 is the default depth stage (`--preset da3`). The Depth Pro 2 presets remain selectable for
non-commercial runs, and `run_all.sh` prints a warning if you pick one.

DA3 lives in its own virtualenv because it pins `numpy<2` while the main environment runs numpy
2.x, so it is invoked as a subprocess and returns an .npz. See `setup_da3.sh`.

Pixal3D's `NOTICE` was audited component by component — every dependency is permissive:

| Component | Licence |
|---|---|
| Pixal3D (Tencent) | MIT |
| TRELLIS.2 (Microsoft) | MIT |
| Direct3D-S2 (DreamTech) | MIT |
| MoGe (Microsoft) | MIT |
| DINOv3 ViT-L/16 | Apache-2.0 (via the ungated `camenduru/` mirror Pixal3D pins) |

**No Hugging Face gate approvals are required anywhere in this stack.**

## Running it

Dependencies are managed with [uv](https://docs.astral.sh/uv/): `pyproject.toml` + `uv.lock`
pin the core environment, and `./setup.sh` runs `uv sync` against it.

```bash
uv sync --extra dev --extra legacy   # or just ./setup.sh, which also fetches weights
uv run pytest -q                     # 78 CPU-only tests

./setup_da3.sh         # DA3 metric depth (Apache-2.0, the default) — separate env, numpy<2
./setup_pixal3d.sh     # Pixal3D: venv, torch cu132, CUDA extensions (~15 min)
./setup.sh             # earlier stack: BEN3 + Depth Pro 2 (non-commercial depth)

./run_pixal3d.sh       # the 3D models — needs the GPU free
./run_all.sh           # BEN3 cut-out + DA3 depth + point cloud/mesh
```

Why three environments instead of one lock: DA3 pins `numpy<2` while the main stack runs
numpy 2.x, and Pixal3D's CUDA extensions need torch built against the system nvcc major
cu132 — none of those can share an interpreter, so each gets its own uv-managed venv.

Per photo you get `out/pixal3d/<name>.glb`, a textured model openable in any glTF viewer or game
engine. The run log is at `out/pixal3d/run.log`.

Useful flags (forwarded to Pixal3D):

```bash
./run_pixal3d.sh --low_vram     # 6.7 GB measured peak instead of 24 GB; fits a 16 GB card, ~29% slower
./run_pixal3d.sh --fov 0.2      # skip MoGe FOV estimation (see Known issues)
./run_pixal3d.sh --resolution 1024
```

## Why cu132 and not cu128

`torch/utils/cpp_extension.py::_check_cuda_version` raises a **hard error** when nvcc's major
version differs from torch's CUDA major, and only *warns* on a minor difference. The system nvcc
is 13.5, so the obvious `cu128` fails every extension build with
`detected CUDA version (13.5) mismatches ... (12.8)`. `cu132` (major 13) matches, leaving only a
13.5-vs-13.2 minor warning, and still ships `sm_120` kernels for the 5090.

Three more build obstacles, each fixed in `setup_pixal3d.sh` with the reason recorded inline:

- **C++ standard.** torch 2.15's own headers now `#error` out under C++17, but o-voxel, CuMesh and
  FlexGEMM each pin `-std=c++17` in their `setup.py`, overriding torch's c++20 default. Patched.
- **Submodules.** CuMesh vendors `cubvh`/`xatlas` and TRELLIS.2 vendors Eigen under
  `o-voxel/third_party/eigen`. Plain clones leave both empty, failing with missing-source and
  `Eigen/Dense: No such file` errors.
- **What to skip.** `natten` and `flexgemm`-as-a-direct-dep are not imported by any file under
  `trellis2/` or `pixal3d/`, and upstream's `sudo apt install libjpeg-dev` is unnecessary because
  `/usr/include/jpeglib.h` is already present. Skipping natten also avoids an sm_120 risk.

Neither repo is pip-installable (no `pyproject.toml`), so both run off `PYTHONPATH`.

## Model inventory

[`MODELS.md`](MODELS.md) lists every model on disk with its exact byte size and licence: the nine
weights the shipped GLBs actually depend on (23.94 GiB), plus the superseded BEN3 / DA3 / Depth Pro 2
/ idol artifacts kept for reference.

## Dependency audit

Every external repo the inference path can reach, checked rather than assumed:

| Repo | Access | Licence | In the run? |
|---|---|---|---|
| `TencentARC/Pixal3D` | 200 | MIT | yes — weights, now local |
| `ZhengPeng7/BiRefNet` | 200 | **MIT** | yes — background removal |
| `camenduru/dinov3-vitl16` | 200 | DINOv3 (commercial OK) | yes — image encoder |
| `valeoai/NAF` | GitHub 200 | — | only if natten builds (it doesn't) |
| `Ruicheng/moge-2-vitl` | 200 but **empty** | **CC-BY-NC-SA-4.0** | bypassed with `--fov` |
| `briaai/RMBG-2.0` | **403** | non-commercial | removed — was the default |
| `facebook/dinov3-vitl16` | 403 | — | never loaded (see below) |
| `black-forest-labs/FLUX.1-dev` | 200 | non-commercial | **not in the path** |

Two of those needed real verification rather than inference:

- **FLUX.1-dev looks like a dependency but is not.** `pipeline.json` names it, and
  `_load_vae()`/`_extract_vae_latent()` call it — but those live in
  `DinoV3VaeProjFeatureExtractor`, a *different class* from the
  `DinoV3ProjFeatureExtractor` that `inference.py` actually constructs. That class has zero VAE
  references, so no gated, non-commercial model is loaded.
- **`pipeline.json` names the gated `facebook/dinov3-vitl16`, but it is never fetched.**
  `from_pretrained` sets `image_cond_model_* = None` ("loaded externally") and `inference.py`
  supplies the ungated `camenduru/` mirror.

## Result

All 7 Fermi photos converted. Each GLB is a valid glTF 2.0 binary with embedded texture:

```
  OK  IMG_20180412_113917151.glb       verts= 625996 tris= 927573 uv=True tex=True
  OK  IMG_20191218_122414.glb          verts= 628128 tris= 923676 uv=True tex=True
  OK  IMG_20200130_082533.glb          verts= 642396 tris= 947228 uv=True tex=True
  OK  PXL_20211019_220025404.glb       verts= 669407 tris= 992777 uv=True tex=True
  OK  PXL_20220307_195514403.glb       verts= 682415 tris= 994236 uv=True tex=True
  OK  PXL_20220307_195531294.glb       verts= 684316 tris= 977996 uv=True tex=True
  OK  PXL_20220317_191426959.glb       verts= 681125 tris= 999575 uv=True tex=True
```

~33-37 MB each, bounding boxes centred within 0.03 of the origin.

## Three bugs that stood between the pipeline and a model

Each of these produced a different error, and each needed its own fix.

### 1. flash_attn is not installed and cannot be

Pixal3D defaults its attention backend to `flash_attn`, which is neither installed nor buildable
for sm_120 here. `pixal3d/modules/attention/config.py` accepts `sdpa`, which is torch's own
`scaled_dot_product_attention` — same maths, no extension, no arch question. `run_pixal3d.sh` now
selects it automatically, preferring flash_attn only if it is genuinely importable.

### 2. The shape and texture stages expect NAF-width features

`DinoV3ProjFeatureExtractor` sets
`proj_channels = embed_dim * 2 if use_naf_upsample else embed_dim`. The shape and texture denoisers
were trained **with** NAF, so their `proj_linear` is `[1536, 2048]`; the sparse-structure stage was
trained without it and is `[1536, 1024]`. That asymmetry is why structure sampling succeeded while
the shape stage died with `addmm: mat1 and mat2 shapes cannot be multiplied (2251x1024 and 2048x1536)`.

Since natten cannot be built here, `_pad_feats()` zero-pads the projected features to 2048. That is
exactly equivalent to zeroing the high-resolution half of the weight, so the projection stays valid
and only the NAF contribution is dropped. Verified numerically, and a too-wide input raises rather
than being silently truncated.

### 3. Mesh extraction OOMs with the models still resident

`fill_holes()` clones vertices and faces onto the device and builds a CuMesh, which needs contiguous
headroom — but by then the four DINOv3 extractors and three 1.3B flow models were still resident.
Sampling had succeeded; only the final step failed. `_release_cond_and_flow_models()` moves them to
CPU after both decoders have run and before the mesh loop. The decoders are deliberately excluded.
A pipeline reused for another image must move the models back; the batch runner uses one process per
image, so that does not apply.

### VRAM gate

`run_pixal3d.sh` refuses to start rather than OOM seven times, printing the offending PIDs:

```
NOT ENOUGH FREE VRAM: 814 MiB free, ~27 GB needed.
```

### Measured peak VRAM (RTX 5090, one photo, 1536 cascade)

| mode | peak VRAM | time | fits 16 GB? |
|---|---|---|---|
| standard | **24,730 MiB (24 GB)** | 87 s | no |
| `--low_vram` | **6,844 MiB (6.7 GB)** | 112 s | yes |

Upstream documents "~18 GB"; the measurement is nearly 7 GB higher, so the gate uses the measured
peaks plus headroom (27,000 MiB standard, 9,000 MiB low-VRAM) rather than the doc figure. The old
20,000 MiB threshold would have let a 24 GB card begin a run that died partway through mesh
extraction.

**On a 16 GB card, run `--low_vram`.** It costs about 29% more wall time and a slightly softer
base-colour texture — the low-VRAM path uses the `1024` cascade instead of `1536`, and its base
colour image measures 2.8 MB against standard's 4.4 MB — but the topology is equivalent: 926,778
triangles and 636,965 vertices against standard's 924,002 and 631,109, with both base-colour and
metallic-roughness textures bound.

If sampling itself OOMs, drop the resolution — the default cascade is `1536`:

```bash
./run_pixal3d.sh --fov 0.2 --resolution 1024
```

### natten does not build here

NAF upsampling pulls in `natten`, which ships **sdist only** and documents Blackwell support for
SM100/SM103 — not the 5090's SM120. Compiling it against the system CUDA 13.5 fails in cmake.
`run_pixal3d.sh` detects this and sets `FERMI3D_NO_NAF=1` automatically, so the run proceeds with
softer high-resolution detail instead of dying. Force it back on with `FERMI3D_NO_NAF=0` if a
working natten ever appears.

Also: **MoGe is CC-BY-NC-SA-4.0**, so bypassing it with `--fov 0.2` is a licence requirement for
the game, not merely a workaround for its empty repo.

## Known issues

Fixed, but worth recording because each one cost a failed batch:

- **`gradio` breaks every transformers import.** Upstream's `setup.sh` installs it, but only
  `app.py` uses it, and gradio needs `huggingface-hub>=1.16` while `transformers 4.57.3` needs
  `<1.0`. The resolver picked hub 2.7.0 and *all seven photos* died on
  `huggingface-hub>=0.34.0,<1.0 is required ... but found 2.7.0`. gradio is now excluded.
- **Filtering downloads by file size omits the config files.** `pipeline.json` and the per-model
  `.json` configs are tiny, so a `--include '*.safetensors'` download silently skipped them.
  Without `pipeline.json`, Pixal3D's `os.path.exists(f"{path}/pipeline.json")` check fails and it
  treats the weights directory as a Hugging Face **repo id**, 404ing on
  `https://huggingface.co/weights/Pixal3D/resolve/main/pipeline.json`. All seven referenced models
  are now fetched, each with its `.json` *and* `.safetensors`.
- **`run_all.sh` startup crawled on `import dash`.** `dash` registers a `pytest11` entry point, so
  pytest imported it — and plotly and narwhals — before running a single test. Tests now run with
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
- **Pixal3D's background remover is gated *and* non-commercial.** `pipeline.json` ships with
  `briaai/RMBG-2.0`, which returns 403 without a BRIA agreement and is not freely commercially
  licensable — so it broke the run *and* violated the game requirement. `BiRefNet.py`'s own default
  is `ZhengPeng7/BiRefNet`: MIT, ungated, same architecture. `setup_pixal3d.sh` now patches both
  pipeline configs and `run_pixal3d.sh` refuses to start if a `briaai/` model is configured.

  Note `pipeline.json` also names the gated `facebook/dinov3-vitl16`, but that one is harmless:
  `from_pretrained` sets `image_cond_model_* = None` ("loaded externally") and `inference.py`
  supplies the ungated `camenduru/` mirror instead.

Still open:

**MoGe FOV estimation is broken upstream.** Pixal3D defaults `MOGE_MODEL_NAME` to
`Ruicheng/moge-2-vitl`, which is an **empty repository** — `model.pt` returns 404. Pass `--fov 0.2`
(Pixal3D's own suggested value), or point it at `microsoft/moge-2-vitb-normal`, which does ship a
real `model.pt` but is a smaller ViT-B variant.

**DA3's metric scale does not respond to focal length.** DA3METRIC-LARGE returns identical depth
for focal lengths from 175 px to 1000 px, and returns `intrinsics=None` regardless of what is
passed in, so it estimates its own scale. When a photo has no EXIF focal length the adapter falls
back to an assumed 60° horizontal FOV and **labels that in the report** — the resulting point
cloud is metric in DA3's own frame, but the camera geometry behind it is a guess.

**Depth values disagreed between depth models.** On one photo Depth Pro 2 reported a ~0.99 m
median and DA3 reported ~1.48 m. Neither has ground truth here, so neither is confirmed correct;
the discrepancy is recorded rather than resolved.

**`Prediction.is_metric` is not an int.** The dataclass annotates it as `int` but the runtime value
is an empty dict, so branching on it fails even for the metric model. The worker validates the
output's plausible metric range instead.

## Verified

- 78 unit tests pass on CPU (`uv run pytest -q`).
- Full BEN3 → DA3 → unproject chain ran end to end on CPU on a real Fermi photo: clean cut-out,
  metric depth (median 1.25 m, sky excluded via DA3's own sky mask), point cloud **and** Poisson
  mesh written, and a depth map whose contrast was inspected visually.
- Pixal3D's environment builds and imports on sm_120 (torch 2.15.0+cu132); all seven modules load.
- **All seven photos ran through Pixal3D on the RTX 5090** and produced valid glTF 2.0 binaries,
  checked by re-parsing each file rather than trusting the writer: UVs, normals and embedded
  textures present on every model, bounding boxes centred within 0.03 of the origin.
- The showcase server was checked over HTTP, not just on disk: every asset returns 200 with the
  right MIME type, and ranged requests return 206 with exactly the requested byte count.

## Showcase

`showcase/` is a self-contained gallery: one card per photo, each opening a `model-viewer` stage
with the model, its source photo overlaid for comparison, and the mesh statistics read back out of
the binary.

```bash
showcase/serve.sh start          # serves on 8899, prints local + LAN URLs
showcase/serve.sh stop|status|logs
```

Rebuild the manifest after regenerating models:

```bash
uv run python showcase/build_showcase.py
```

It walks `out/pixal3d/*.glb`, copies each source photo and a thumbnail into the served tree, and
writes `manifest.json` with per-model triangle/vertex counts, file sizes, bounding-box extent and
the extensions actually used — all parsed from the GLB, never estimated.

Two details worth knowing:

- **Port 8080 is dead on this machine.** Something holds it and answers connections with
  `ECONNREFUSED` even though a listener is bound, so the showcase defaults to 8899. Verified by
  binding the same server to 8080, 8091 and 8899 in one shot: only 8080 failed.
- **The server runs under `systemd --user`.** A plain backgrounded process is reaped when the
  starting shell exits, and the page silently stops responding.

## Not yet done

- **No multi-view fusion.** Each model comes from a single photo, so the side facing away from the
  camera is inferred rather than observed.
- **Textures are soft.** NAF is off (see below), so the high-frequency half of the attention
  features contributes nothing; detail is slightly smoother than a NAF-enabled run would give.
- **No scale calibration.** Models are normalised to a unit-ish box; `--fov 0.2` is an assumption,
  not a measurement, because the MoGe FOV estimator repo is empty.

## Layout

```
fermi3d/
├── pyproject.toml          # uv project: core deps, dev/legacy extras, cu128 torch index
├── uv.lock                 # locked resolution (uv sync reproduces the env exactly)
├── setup.sh                # earlier stack: BEN3 + Depth Pro 2 (non-commercial — see above)
├── setup_da3.sh            # DA3 metric depth (Apache-2.0)
├── setup_pixal3d.sh        # current stack: venv, torch cu132, CUDA extensions
├── run_pixal3d.sh          # serial Pixal3D run, one process per photo
├── run_all.sh              # BEN3 + DA3 depth + point cloud/mesh
├── src/fermi3d/            # typed pipeline: ports/adapters/pipeline/report/retexture
├── tests/                  # 78 CPU-only tests
├── showcase/               # web gallery: build_showcase.py, serve.py, serve.sh
│   ├── index.html          # model-viewer gallery, photo overlay, mesh stats
│   ├── build_showcase.py   # GLB → manifest.json + thumbnails + copied sources
│   ├── serve.py            # HTTP server: glb MIME types, ranged responses
│   ├── models/             # meshopt+webp compressed GLBs (~7 MB each), generated
│   ├── full/               # uncompressed GLBs (~33 MB each), generated
│   ├── core/               # JPEG/PNG-texture GLBs for viewers without WebP, generated
│   ├── thumbs/ source/     # generated thumbnails and copies of the original photos
│   └── vendor/             # model-viewer 3.5.0, vendored so the page works offline
├── colab/grog3d.ipynb      # superseded; kept for reference
└── weights/                # checkpoints (Pixal3D 18 GB, DA3 1.3 GB), gitignored
```

## Not run here

- **grog3d** (facebook/grog3d) needs ≥48 GB of VRAM *and* is FAIR Noncommercial — disqualified on
  licence as well as hardware. `colab/grog3d.ipynb` is kept for reference only.

## Licence

This repository's own code is **MIT** (see `LICENSE`). The models it downloads are governed by
their own licences, catalogued in [MODELS.md](MODELS.md); the generated GLBs are covered by the
licences of the models that produced them, which is the whole point of the stack table above.