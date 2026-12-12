# fermi3d — any photo to a textured 3D model

Turns a photograph into a textured 3D model (GLB) you can open in any glTF viewer or drop into a
game engine. Two ways in: a **web page** where you pick photos and watch jobs queue, or a **serial
CLI batch runner**.

Built on [Pixal3D](https://github.com/TencentARC/Pixal3D) (MIT), whose entire dependency chain is
permissive — see [MODELS.md](MODELS.md) for every model, its exact size on disk and its licence.
No Hugging Face gate approvals are required anywhere.

```
requirements:  NVIDIA GPU (16 GB+ with --low_vram) · CUDA 13.x toolkit · ~23 GB disk · Linux
install:       uv sync --extra dev && ./setup_pixal3d.sh
check:         .venv/bin/python -m fermi3d.webapp.doctor
run:           .venv/bin/python -m fermi3d.webapp.server    →  http://127.0.0.1:8899/
```

## Requirements

Nothing here is optional for the GPU path. The doctor reports each one with the command that fixes
it, so you can check before committing to a 23 GB download.

| | Needed | Notes |
|---|---|---|
| GPU | NVIDIA, **16 GB+** | 24 GB runs the standard mode; 16 GB needs `--low_vram`. No AMD/Apple Silicon support. |
| CUDA | **13.x** toolkit | torch hard-fails extension builds when nvcc's major differs from torch's. See [Troubleshooting](#troubleshooting). |
| Disk | **~23 GB** weights + ~15 min of builds | `setup_pixal3d.sh` fetches them. |
| OS | Linux | The CUDA extension builds assume a Linux toolchain. Windows/macOS untested. |
| Python | 3.11+ | via uv. |
| RAM | 32 GB+ recommended | The extensions are compiled with `MAX_JOBS=8` by default. |

**No GPU?** The test suite runs entirely on CPU and needs only `uv sync --extra dev`. You can also
run the doctor to see what a machine is missing. There is no CPU inference path — Pixal3D needs
CUDA.

## Fresh clone, in order

Everything needed at runtime is gitignored — `vendor/`, `weights/`, `.venv/`, `data/`, `in/`,
`out/`. A clone is ~2.5 MB and cannot convert anything until you build the environment.

```bash
# 1. Python environment: numpy, pillow, pytest, ruff, mypy. Seconds.
uv sync --extra dev

# 2. See where you stand. No GPU, no weights, no downloads — just a verdict.
#    Safe at any point, including before any weights exist.
.venv/bin/python -m fermi3d.webapp.doctor

# 3. The inference stack: .venv-pixal3d, torch cu132, CUDA extensions, ~23 GB of weights.
./setup_pixal3d.sh

# 4. Run the doctor again; it should now say "Environment ready".
.venv/bin/python -m fermi3d.webapp.doctor

# 5. Serve.
.venv/bin/python -m fermi3d.webapp.server     # http://127.0.0.1:8899/
```

Step 2 is the one to reach for when something is wrong: it prints every gap with the exact command
that fixes it and exits non-zero if anything failed.

> **Use `.venv/bin/...`, not `uv run`.** `uv run` re-syncs to `uv.lock` before every invocation.
> On a fresh clone that is harmless. It matters if your `.venv` predates the 2026-12-12 removal of
> the BEN3/Depth Pro 2/idol stack, which left ~130 packages installed that the lock does not
> describe — a sync would uninstall them. Pass `uv run --no-sync` if you must.

## Web app

```bash
.venv/bin/python -m fermi3d.webapp.server     # or: showcase/serve.sh start  (runs under systemd --user)
```

- Drop one or more photos. **Low-VRAM mode is on by default** (~7 GB peak instead of ~25 GB).
- **Batch** (default): each photo becomes its own model. Tick **Fuse** to combine several photos
  into one model — they are placed evenly around the object (first photo = front view), so it works
  best on shots actually taken walking around the subject.
- Submitting while the GPU is too busy, or while the environment is incomplete, is **rejected with
  the exact numbers** — never silently queued. Retry from the job table once the card is free.
- Finished models get an **⛶ enlarge** button (drag to orbit, scroll/pinch to zoom) and a **delete**
  button that removes the job, its GLB and its staged uploads.

State survives restarts: an append-only fsynced journal records every job event *before* the
projection is written, a corrupt projection is archived and healed from the journal, and jobs left
RUNNING by a restart are marked failed on boot so you can retry them. Your browser keeps an outbox
of every submit and auto-retries it against an idempotent repush endpoint, so a lost response does
not lose a job.

### Exposing it on your network

The server binds **0.0.0.0 by default** — deliberately, so a phone on the same Wi-Fi can reach the
page and upload.

**There is no authentication and no Origin/CSRF check.** Anyone who can route to the port can
upload photos, **delete any job and its GLB and staged uploads**, and occupy the GPU (every submit
is gated on free VRAM and runs serially). A page you visit in any browser can POST to
`http://<lan-ip>:8899/...` without a preflight. This is a considered trade for a trusted home
network, not an oversight; if that ever stops being true, the two levers are `--host 127.0.0.1`
(put it behind a reverse proxy you control) or a shared token checked in `http_api.dispatch`.

What *is* enforced regardless of who is calling: uploads must decode as JPEG/PNG/WebP under 40 MB,
model downloads are contained to `models_dir` by path, request bodies are capped at 48 MB, and
directory listings are refused.

## Command line

```bash
mkdir -p in && cp your-photos/*.jpg in/      # in/ is gitignored; create it first
./run_pixal3d.sh                             # every photo in in/ -> out/pixal3d/<name>.glb
FERMI3D_SOURCE=/some/dir ./run_pixal3d.sh    # or point it somewhere else
```

Runs serially, one process per photo, so the CUDA context is torn down between them. Refuses to
start rather than OOM seven times, printing the offending PIDs. The run log is
`out/pixal3d/run.log`.

Useful flags, forwarded to Pixal3D:

```bash
./run_pixal3d.sh --low_vram        # 6.7 GB peak instead of 24 GB; fits a 16 GB card, ~29% slower
./run_pixal3d.sh --fov 0.35        # override the default manual FOV (0.2 rad)
./run_pixal3d.sh --resolution 1024 # drop the cascade if sampling itself OOMs
FERMI3D_FOV=0.3 ./run_pixal3d.sh   # same override for callers that set env instead of flags
```

The webapp honours the same `FERMI3D_FOV`. MoGe FOV estimation is never attempted by either entry
point — see [Limitations](#limitations).

### Picking a mode

Measured on an RTX 5090, one photo, 1536 cascade. Upstream documents "~18 GB"; the measurement is
nearly 7 GB higher, so the gates use the measured peaks plus headroom, not the doc figure.

| mode | peak VRAM | time | fits 16 GB? |
|---|---|---|---|
| standard | **24,730 MiB** | 87 s | no |
| `--low_vram` | **6,844 MiB** | 112 s | yes |

**Both modes now run the 1536 cascade.** Upstream Pixal3D defaults the cascade to
`1024 if --low_vram else 1536`, which quietly halves output resolution whenever low-VRAM mode is
on. That coupling is not necessary — `low_vram` is purely model residency (every `self.low_vram`
branch in the pipeline is a `to(device)`/`cpu()` pair) — and upstream documents
`--low_vram --resolution 1536` as supported. So the cascade is pinned explicitly in both
`run_pixal3d.sh` and the webapp, and quality no longer depends on the memory toggle.

> ⚠️ **The 6,844 MiB figure above was measured against a 1024 cascade and no longer describes
> low-VRAM mode.** The new peak is above it and below 24,730, and nothing has been measured inside
> that range. The low-VRAM VRAM gate (9,000 MiB) is therefore stale and may admit a run that then
> OOMs. It is deliberately left at the stale value rather than replaced with an invented number;
> a low-VRAM job records `vram_free_mib`, so the first real run says exactly how far short it fell.

To go back to the cheaper cascade, pass it explicitly: `./run_pixal3d.sh --low_vram --resolution
1024`, or set `FERMI3D_RESOLUTION=1024`.

Low-VRAM mode additionally uses a slightly softer base-colour texture, but equivalent topology
(~926k triangles vs ~924k). **On a 16 GB card, use it.**

The standard peak above is one photo. Across inputs it ranges 24,730 → ≥28,876 MiB, which is why the
VRAM gate asks for 29,500 MiB rather than the calibration peak plus a small margin.

## Limitations

Read these before you expect something specific.

- **No scale calibration.** Models are normalised to a unit-ish box. `--fov 0.2` is Pixal3D's own
  suggested value and an assumption, not a measurement.
- **The side facing away from the camera is inferred, not observed.** One photo in, one model out;
  the back is hallucinated.
- **Fusion needs photos taken walking around the subject.** It synthesises poses on an even orbit,
  so photos at differing distance or height fuse poorly.
- **Textures are soft.** NAF upsampling is off (see below), so the high-frequency half of the
  attention features contributes nothing.
- **MoGe FOV estimation is disabled by design.** Pixal3D's upstream default estimates camera FOV
  with `Ruicheng/moge-2-vitl`, which is an **empty repository** (`model.pt` hard-404s) under a
  CC-BY-NC-SA licence this project excludes. Both entry points pass a manual `--fov` instead. There
  is deliberately no option to re-enable it.

## Troubleshooting

**Start with the doctor.** `.venv/bin/python -m fermi3d.webapp.doctor` checks venv, vendor sources,
patch state, weights, rembg licence, free VRAM against the measured gates, torch arch kernels for
*your* GPU, and natten — and prints the fix command for anything wrong. It also runs at server boot
and is served at `/api/health`, where the UI banners it.

**CUDA major mismatch.** `torch/utils/cpp_extension.py` raises a hard error when nvcc's major
differs from torch's CUDA major, and only warns on a minor difference. `setup_pixal3d.sh` installs
torch **cu132** because a CUDA 13.x system is the common case; on a CUDA 12.x box either install a
13.x toolkit or change the index in that script, and check the wheel carries your GPU's arch
kernels. `CUDA_HOME` is resolved (env var → `/usr/local/cuda` → `/usr/local/cuda-13` → `nvcc` on
PATH), not assumed to be `/opt/cuda`.

**`vendor/Pixal3D` must stay patched.** `patches/pixal3d.patch` is **not upstream** and the
pipeline needs it: without it, NAF-off crashes on a feature-width mismatch (the shape and texture
denoisers were trained with NAF, so their `proj_linear` is `[1536, 2048]` while the
sparse-structure stage is `[1536, 1024]`) and mesh extraction OOMs even on 32 GB cards.
`setup_pixal3d.sh` applies it idempotently and the doctor verifies it. A fresh clone of Pixal3D
also leaves CuMesh's `cubvh`/`xatlas` and TRELLIS.2's vendored Eigen empty — the script initialises
those submodules.

**natten does not build.** NAF upsampling needs it; it ships sdist only and documents Blackwell
support for SM100/SM103, not the 5090's SM120. `run_pixal3d.sh` detects this and sets
`FERMI3D_NO_NAF=1` automatically, so runs proceed with softer high-res detail instead of dying.
Force it back with `FERMI3D_NO_NAF=0` if a working natten ever appears.

**"not enough free VRAM".** The gate quotes free vs needed in MiB. Both modes need the card to
themselves, so stop whatever holds it (`nvidia-smi --query-compute-apps=pid,used_memory
--format=csv`) or use `--low_vram`.

**A run that OOMs despite passing the gate.** The gate admits against ONE figure, but the 1536
cascade's footprint scales with the input's *active voxel count*, not its pixel count — observed
24,730 MiB on the calibration photo versus ≥28,876 MiB on a 1024×1024 PNG. The standard threshold is
therefore set to 29,500 MiB, above the worst input seen, which means standard mode is refused
whenever more than ~3 GiB of the card is already taken. That refusal is deliberate: a clear
"not enough free VRAM" beats a two-and-a-half-minute run that dies near the end. **A job never
re-runs itself at a smaller cascade** — an automatic retry used to exist and was removed because it
silently returned the 1024 (low-VRAM) model while the job still said "standard".

**Reading a failure.** Each job records the free VRAM at the moment its run started (`vram_free_mib`,
also in `/api/jobs`) — that is what tells "the gate was wrong" apart from "something else was on the
card". An OOM is called out in plain language above the traceback, with the fix named. The captured
log keeps Pixal3D's `[Stage]` banners *alongside* the last 40 lines: a torch traceback runs to 40+
lines and would otherwise consume the entire tail, discarding the only record of which stage died.

## Development

```bash
.venv/bin/python -m pytest -q    # 121 CPU-only tests (+ a node suite for the page's render logic)
.venv/bin/ruff check .           # lint
.venv/bin/mypy                   # type check
```

The webapp is layered with dependencies pointing inward, all under `src/fermi3d/webapp/`:
`jobs.py` (domain: immutable records and the legal transition table) → `journal.py` / `store.py`
(durability) → `gpu.py` / `doctor.py` / `runner.py` (adapters behind ports) → `service.py`
(orchestration) → `http_api.py` (pure dispatch, testable without sockets) → `server.py` (HTTP
shell). Every port has a named fake in `tests/webapp_fakes.py`, so the whole suite needs no GPU.

## Licence

This repository's own code is **MIT** (see `LICENSE`). The models it downloads are governed by
their own licences, catalogued with exact byte sizes in [MODELS.md](MODELS.md); the generated GLBs
are covered by the licences of the models that produced them, which is the whole point of the
Pixal3D stack.
