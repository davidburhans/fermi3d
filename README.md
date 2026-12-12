# fermi3d — any photo to a textured 3D model, commercially usable

Turns photographs into textured 3D models — from the command line or from a web page where you
pick the photos yourself — using only models whose licences permit **commercial use of the
models themselves** (not merely of their outputs).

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

### Fresh clone, in order

Everything the repo needs at runtime is gitignored — `vendor/`, `weights/` (~23 GB), `.venv/`,
`data/`, `in/`, `out/`. A clone is ~3 MB and cannot convert anything until you build the
environment. In order:

```bash
# 1. The webapp's own environment (numpy + pillow + the test/lint tools). Seconds.
uv sync --extra dev

# 2. See where you stand. No GPU, no weights, no downloads — just a verdict.
.venv/bin/python -m fermi3d.webapp.doctor

# 3. The inference stack. ~23 GB of weights, ~15 min of CUDA extension builds.
#    Needs an NVIDIA GPU and a CUDA 13.x toolkit (see "Running on another machine").
./setup_pixal3d.sh

# 4. Run it again; it should now say "Environment ready".
.venv/bin/python -m fermi3d.webapp.doctor

# 5. Serve.
.venv/bin/python -m fermi3d.webapp.server     # http://127.0.0.1:8899/
```

Step 2 is the one to reach for when something is wrong: it prints every gap with the exact
command that fixes it, and exits non-zero if anything failed. It is safe to run at any point,
including before any weights exist.

**Which setup script?** There are three, and only one is current:

| Script | Stack | Use it when |
|---|---|---|
| `setup_pixal3d.sh` | **Pixal3D — current, MIT throughout** | you want the models this README describes |
| `setup_da3.sh` | DA3 metric depth (Apache-2.0) | you only need the depth stage |
| `setup_legacy.sh` | BEN3 + Depth Pro 2 + idol — **non-commercial** | you are reproducing the old results |

`setup_legacy.sh` was called `setup.sh` until 2026-12-12, which made it the obvious thing to
run on a fresh clone while installing the licence-disqualified pipeline.

### Web app (the easy way)

A local web page where you choose photos, watch jobs queue, and view the results:

```bash
./setup_pixal3d.sh                         # once: env + weights (~23 GB)
.venv/bin/python -m fermi3d.webapp.server  # binds 0.0.0.0:8899 — see "Exposing it on your network"
```

> **Do not use `uv run` or `uv sync` against `.venv` once setup has run.** `uv run` syncs to
> `uv.lock` by default, and `setup_legacy.sh` step 2 installs the vendor packages (ben3, depth-pro-2,
> idol) plus open3d/scikit-image/opencv/trimesh **outside the lock** — so a sync uninstalls all
> of them: 132 packages with `--extra dev`, still 91 with `--extra legacy`. Call the venv's
> binaries directly (`.venv/bin/...`), or pass `uv run --no-sync`.

- Drop one or more photos; **Low-VRAM mode is on by default** (~7 GB peak instead of ~25 GB).
- **Batch** (default): each photo becomes its own model. Tick **Fuse** to combine several photos
  into one model via Pixal3D's multi-view path — the photos are placed evenly around the object
  (first photo = front view), so it works best on shots actually taken walking around the subject.
- Submitting while the GPU is too busy is **rejected with the exact numbers** (free vs needed MiB),
  never silently queued; retry from the job table once the card is free.
- Finished models get an **⛶ enlarge** button (large preview — drag to orbit, scroll/pinch to
  zoom) and a **delete** button (removes the job, its GLB, and its staged uploads).
- The server runs an **environment doctor** at boot and serves it at `/api/health`; the page
  banners anything wrong (missing venv, unapplied patches, busy GPU) before you click Convert.
- State survives restarts: an append-only fsynced journal records every job event before the
  projection is written, a corrupt projection is archived and healed from the journal, and jobs
  left RUNNING by a restart are marked failed on boot so you can retry them.
- Your browser keeps an outbox of every submit and auto-retries it against the server's
  idempotent repush endpoint, so a lost response never loses a job.

### Command line

Dependencies are managed with [uv](https://docs.astral.sh/uv/): `pyproject.toml` + `uv.lock`
pin the *core* environment, and `./setup_legacy.sh` runs `uv sync` against it before layering the
vendor packages on top with `uv pip install` (see the warning above — the lock does not
describe what setup installs).

```bash
.venv/bin/python -m pytest -q    # 173 CPU-only tests
.venv/bin/ruff check .           # lint
.venv/bin/mypy                   # type check (src/fermi3d only)

./setup_da3.sh         # DA3 metric depth (Apache-2.0, the default) — separate env, numpy<2
./setup_pixal3d.sh     # Pixal3D: venv, torch cu132, CUDA extensions (~15 min)
./setup_legacy.sh    # SUPERSEDED stack: BEN3 + Depth Pro 2 (non-commercial — see above)

./run_pixal3d.sh       # the 3D models — needs the GPU free; photos from in/ (or FERMI3D_SOURCE=dir)
./run_all.sh           # BEN3 cut-out + DA3 depth + point cloud/mesh
```

`in/` is gitignored, so on a fresh clone create it first: `mkdir -p in` and copy photos in
(the webapp needs no such folder — you upload through the page).

Why three environments instead of one lock: DA3 pins `numpy<2` while the main stack runs
numpy 2.x, and Pixal3D's CUDA extensions need torch built against the system nvcc major
cu132 — none of those can share an interpreter, so each gets its own uv-managed venv.

Per photo you get `out/pixal3d/<name>.glb`, a textured model openable in any glTF viewer or game
engine. The run log is at `out/pixal3d/run.log`.

Useful flags (forwarded to Pixal3D):

```bash
./run_pixal3d.sh --low_vram     # 6.7 GB measured peak instead of 24 GB; fits a 16 GB card, ~29% slower
./run_pixal3d.sh --fov 0.35     # override the default manual FOV (0.2 rad)
./run_pixal3d.sh --resolution 1024
FERMI3D_FOV=0.3 ./run_pixal3d.sh  # same override, for callers that set env instead of flags
```

The webapp honours the same `FERMI3D_FOV` variable (default 0.2 rad). MoGe FOV estimation is
never attempted by either entry point — see Known issues for why.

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

Historical validation run — the project started from the developer's pet photos ("Fermi"), but the
tool itself is general-purpose: any photo folder in, any models out. All 7 validation photos
converted; each GLB is a valid glTF 2.0 binary with embedded texture:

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

**MoGe FOV estimation is not used, by design.** Pixal3D's upstream default estimates the camera
FOV with MoGe-2 from `Ruicheng/moge-2-vitl` — an **empty repository** (`model.pt` hard-404s,
observed live) under a CC-BY-NC-SA licence this project excludes. Both entry points therefore
default to the manual `--fov 0.2` (Pixal3D's own suggested value): the webapp via `FERMI3D_FOV`
(a non-positive or malformed value falls back to the default rather than walking into the 404),
the CLI via the same variable or an explicit `--fov` (a bad `FERMI3D_FOV` is a hard error).
There is deliberately no option to re-enable MoGe.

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

- 173 unit tests pass on CPU (`.venv/bin/python -m pytest -q`), and `ruff check .` plus `mypy`
  are clean over `src/fermi3d`.
- Full BEN3 → DA3 → unproject chain ran end to end on CPU on a real Fermi photo: clean cut-out,
  metric depth (median 1.25 m, sky excluded via DA3's own sky mask), point cloud **and** Poisson
  mesh written, and a depth map whose contrast was inspected visually.
- Pixal3D's environment builds and imports on sm_120 (torch 2.15.0+cu132); all seven modules load.
- **All seven photos ran through Pixal3D on the RTX 5090** and produced valid glTF 2.0 binaries,
  checked by re-parsing each file rather than trusting the writer: UVs, normals and embedded
  textures present on every model, bounding boxes centred within 0.03 of the origin.
- The showcase server was checked over HTTP, not just on disk: every asset returns 200 with the
  right MIME type, and ranged requests return 206 with exactly the requested byte count.

## Web app

`showcase/` is the web front end: drop photos, watch the job queue, and view finished models in a
`model-viewer` stage. The server is `fermi3d.webapp.server`; `showcase/serve.py` is a thin entry
point over it, and `showcase/serve.sh` runs it under `systemd --user`.

```bash
showcase/serve.sh start          # serves on 8899, prints local + LAN URLs
showcase/serve.sh stop|status|logs
```

### Exposing it on your network

The server binds **0.0.0.0 by default** — deliberately, so a phone on the same Wi-Fi can reach
the page and upload. `showcase/serve.sh` passes `--host 0.0.0.0` explicitly and prints the LAN URL.

**There is no authentication and no Origin/CSRF check.** Anyone who can route to the port can:

- upload photos (40 MB each, `POST /api/upload`),
- **delete any job and its GLB and staged uploads** (`POST /api/job/<id>/delete`), and
- occupy the GPU, since every submit is gated on free VRAM and runs serially.

A page you visit in any browser can POST to `http://<lan-ip>:8899/...` without a preflight, so the
delete endpoint is reachable from the open internet only as far as your router forwards it — but
from any device on the LAN it is one `fetch` away. This is a considered trade for a trusted home
network, not an oversight; if that ever stops being true, the two levers are `--host 127.0.0.1`
(put it behind a reverse proxy you control) or a shared token checked in `http_api.dispatch`.

What *is* enforced regardless of who is calling: uploads must decode as JPEG/PNG/WebP under 40 MB,
model downloads are contained to `models_dir` by path (not by string prefix), request bodies are
capped at 48 MB, and directory listings are refused.

The layout of the code behind it (all under `src/fermi3d/webapp/`), dependencies pointing inward:

- `jobs.py` — the domain: immutable `Job` records and the legal transition table.
- `journal.py` — append-only, fsynced event log; the recovery source of truth.
- `store.py` — job store: journal-before-mutate writes, corrupt-proof projection.
- `gpu.py` — free-VRAM probe (port) + `nvidia-smi` adapter; measured gate thresholds.
- `doctor.py` — environment preflight (venv, vendor, patch state, weights, rembg
  licence, VRAM, torch arch kernels, natten); runs at boot, served at `/api/health`,
  runnable standalone as `python -m fermi3d.webapp.doctor`, and its fast
  filesystem-only subset (`blocking_gaps`) gates every submit.
- `multiview.py` — synthesizes the posed `transforms.json` the multi-view path needs.
- `runner.py` — Pixal3D subprocess adapter (port + real impl).
- `service.py` — orchestration: submit gate (environment gaps first, then free VRAM),
  serial worker, post-processing.
- `http_api.py` — pure request dispatch (testable without sockets).
- `server.py` — the stdlib HTTP shell wiring it all together.

Two details worth knowing:

- **Port 8080 is dead on this machine.** Something holds it and answers connections with
  `ECONNREFUSED` even though a listener is bound, so the server defaults to 8899.
- **The server runs under `systemd --user`.** A plain backgrounded process is reaped when the
  starting shell exits, and the page silently stops responding.

## Not yet done

- **Fusion quality depends on your photos.** Multi-view fusion exists (the Fuse checkbox), but it
  synthesizes camera poses by spreading the photos evenly on an orbit; photos not actually taken
  walking around the subject at similar distance and height fuse poorly. A single photo still
  infers the side facing away from the camera rather than observing it.
- **Textures are soft.** NAF is off (see below), so the high-frequency half of the attention
  features contributes nothing; detail is slightly smoother than a NAF-enabled run would give.
- **No scale calibration.** Models are normalised to a unit-ish box; `--fov 0.2` is an assumption,
  not a measurement, because the MoGe FOV estimator repo is empty.

## Layout

```
fermi3d/
├── pyproject.toml          # uv project: core deps, dev/legacy extras, cu128 torch index
├── uv.lock                 # locked resolution (uv sync reproduces the env exactly)
├── setup_legacy.sh       # SUPERSEDED stack: BEN3 + Depth Pro 2 (non-commercial)
├── setup_da3.sh            # DA3 metric depth (Apache-2.0)
├── setup_pixal3d.sh        # current stack: venv, torch cu132, CUDA extensions
├── run_pixal3d.sh          # serial Pixal3D run, one process per photo
├── run_all.sh              # BEN3 + DA3 depth + point cloud/mesh
├── patches/pixal3d.patch   # fermi3d fixes to vendor/Pixal3D (NAF guard, feature
│                           #   width padding, VRAM release) — setup applies them;
│                           #   they are NOT upstream and the pipeline needs them
├── src/fermi3d/            # typed pipeline: ports/adapters/pipeline/report/retexture
│   └── webapp/             # photo->3D web app: jobs/journal/store/gpu/doctor/
│                           #   multiview/runner/service/http_api/server
├── tests/                  # 173 CPU-only tests
├── showcase/               # web front end
│   ├── index.html          # upload + job queue + model gallery (model-viewer)
│   ├── serve.py            # thin entry point over fermi3d.webapp.server
│   ├── serve.sh            # systemd --user start/stop/status/logs
│   └── vendor/             # model-viewer 3.5.0, vendored so the page works offline
├── in/                     # default photo folder for the CLI runs (gitignored)
├── data/                   # webapp state: journal, jobs.json, uploads/, models/ (gitignored)
├── colab/grog3d.ipynb      # superseded; kept for reference
└── weights/                # checkpoints (Pixal3D 18 GB, DA3 1.3 GB), gitignored
```

## Not run here

- **grog3d** (facebook/grog3d) needs ≥48 GB of VRAM *and* is FAIR Noncommercial — disqualified on
  licence as well as hardware. `colab/grog3d.ipynb` is kept for reference only.

## Running on another machine

The stack was proven on one box (RTX 5090, CUDA 13.5, Linux). What generalizes and
what doesn't:

**Reproducible by design**

- Every vendor repo is cloned at an exact pinned commit (`setup_pixal3d.sh`,
  `setup.sh`, `setup_da3.sh`), and the fermi3d source fixes to Pixal3D live in
  `patches/pixal3d.patch`, applied idempotently by setup. They are NOT upstream —
  without them NAF-off crashes on a feature-width mismatch and mesh extraction
  OOMs even on 32 GB cards.
- The server runs an environment **doctor** at boot (also at `/api/health`, and
  banner-ed in the UI): venv, vendor sources, patch state, weights, rembg licence,
  free VRAM vs the measured gates, torch arch kernels for *this* GPU, natten.
  A broken machine gets a diagnosis with fix commands before anyone clicks Convert.
- CUDA extension arch is auto-detected from the GPU (`nvidia-smi` compute_cap,
  override with `FERMI3D_CUDA_ARCH`); the old hardcoded sm_120 only worked on a 5090.

**Machine-dependent — expect to adapt**

- **CUDA toolkit major must match the torch wheel major.** The cu132 index is
  chosen for a CUDA 13.x system nvcc; torch hard-fails extension builds on a
  major mismatch. On a CUDA 12.x box, install a 13.x toolkit or change the index
  in `setup_pixal3d.sh` (and check the wheel carries your GPU's arch kernels).
- **VRAM.** Gates use measured peaks + headroom: ~9 GB free for low-VRAM mode,
  ~27 GB for standard. Smaller cards: low-VRAM mode only. The doctor tells you
  which mode fits before you submit.
- **Linux + systemd** for `serve.sh` (the UI works without it — run
  `.venv/bin/python -m fermi3d.webapp.server` directly). Windows/macOS are untested;
  the CUDA extension builds assume a Linux toolchain.
- **natten cannot build for sm_120** (and ships no wheels elsewhere either); NAF
  upsampling stays off, costing slightly softer high-res detail. The doctor warns.
- **Network + Hugging Face access** for weights (~23 GB) and the ungated DINOv3
  mirror; no gate approvals are required anywhere in the stack.

## Licence

This repository's own code is **MIT** (see `LICENSE`). The models it downloads are governed by
their own licences, catalogued in [MODELS.md](MODELS.md); the generated GLBs are covered by the
licences of the models that produced them, which is the whole point of the stack table above.