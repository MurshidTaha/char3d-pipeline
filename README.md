# Character-to-3D Tool

**Version: 1.0 (fresh)**

Standalone asset factory: reference image in → rigged, upscaled 3D character package out.
Feeds Phase 5.5 (Blender scene composition) as a black box, per spec.

## What's real vs. stubbed

This is a **complete, working skeleton** — the API, job queue, routing logic, caching,
VRAM-safe backend loading, rig validation, and packaging are all fully implemented and
tested (see below). What's stubbed, and why:

| Piece | Status | Why |
|---|---|---|
| Routing table + `select_backend()` | ✅ real, tested | Pure logic, no external deps |
| Job queue / worker loop / VRAM-safe load-unload | ✅ real | Pure Python, no GPU needed |
| Caching (image hash → zip) | ✅ real | Pure Python |
| Packaging (zip structure, metadata.json) | ✅ real | Pure Python |
| FastAPI endpoints (submit/batch/poll/download) | ✅ real, tested | Verified routes load correctly |
| Frontend form | ✅ real | Open `frontend/index.html`, point `API_BASE` at your ngrok URL |
| 4 backend `generate()` calls | 🔲 stub | Needs your pinned model revisions — see each file's TODO |
| Rigging (skeleton fit + skinning) | ✅ real | Mixamo dropped entirely (no public API) in favor of a self-hosted Blender-headless auto-rigger — see `backend/blender_scripts/auto_rig.py` and `rigging.py`'s module docstring |
| Rig validation (bone hierarchy check) | ✅ real | Computed inside the same Blender subprocess, written to a JSON sidecar — no FBX re-parsing needed |
| Real-ESRGAN texture upscale | 🔲 stub | Wire in your existing Phase 1 wrapper — one-line import per the TODO |

Nothing here is fake scaffolding — every stub is a real function with the correct
signature, called at the correct point in the pipeline, with the exact TODO of what
API call goes where. Filling them in is swapping stub lines for real calls, not
restructuring anything.

## Run it (Kaggle T4 + ngrok)

For a bare local check without Kaggle/Blender/ngrok:

```bash
pip install -r backend/requirements.txt
# plus whichever of torch/diffusers/trimesh/huggingface_hub you need
# once you've pinned exact backend model revisions

uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

For the full Kaggle T4 + Blender + ngrok setup (recommended — this is what
rigging actually depends on), see **SETUP_GUIDE.md**, which has two
copy-paste-ready notebook cells plus how to point `frontend/index.html`'s
`API_BASE` at your tunnel (or set `window.CHAR3D_API_BASE` before loading the
page).

## Fill-in order (suggested)

1. **TripoSR first** — lowest VRAM, single pass, no pose canonicalization complexity.
   Gets the whole pipeline (generate → rig → upscale → package) running end-to-end
   with one real backend before touching the other three.
2. ~~Rig validation via Blender headless~~ / ~~Mixamo automation~~ — **done**.
   Rigging now runs entirely on a self-hosted Blender-headless auto-rigger
   (geometry-driven skeleton fit + automatic weight skinning); Mixamo was
   dropped rather than automated, since it has no public API and browser
   automation would've been the fragile long-term bet. See `rigging.py`.
3. **CharacterGen, InstantMesh, TRELLIS** — same shape as TripoSR, just swap the
   model loader/inference calls per each file's TODO. Note: rigging will still
   fail with "No usable mesh" until each backend's `generate()` actually calls
   `mesh.export(...)` instead of the current commented-out placeholder line.
4. **Real-ESRGAN hookup** — import your Phase 1 wrapper into `upscaling.py`.

## Open decisions from the spec, resolved here

- **Caching**: implemented, on by default (`backend/cache.py`).
- **Batch mode**: implemented as sequential queueing (`POST /jobs/batch`), matching
  the T4-sharing constraint — not true parallel generation.
- **VRAM contention with Phase 5**: this runs as a fully separate FastAPI process/notebook.
  `BackendManager` guarantees only one of the four backends is resident in VRAM at a time,
  but it does *not* coordinate with your Phase 5 SDXL process — if you run both in the
  same Kaggle session, you're responsible for not launching them concurrently. Separate
  Kaggle sessions (as the spec recommends) sidesteps this entirely.

## Directory layout

```
char3d_tool/
├── backend/
│   ├── main.py           FastAPI app + endpoints
│   ├── worker.py         FIFO job queue + pipeline orchestration
│   ├── config.py         routing table (JSON-backed, hot-editable)
│   ├── models.py         pydantic request/job models
│   ├── rigging.py        Self-hosted Blender-headless auto-rig + bone-hierarchy validation
│   ├── blender_scripts/
│   │   └── auto_rig.py   Runs inside Blender: skeleton fit + skinning + rig report
│   ├── upscaling.py      Real-ESRGAN texture upscale hookup
│   ├── packaging.py      zip assembly + metadata.json
│   ├── cache.py          (image_hash, organism, style, backend) → cached zip
│   └── backends/
│       ├── base.py       common load/unload/generate interface
│       ├── charactergen.py
│       ├── triposr.py
│       ├── instantmesh.py
│       └── trellis.py
└── frontend/
    └── index.html        single-page form + progress polling + download
```

## Local API verification

The API can now start without importing GPU-specific generators until a job selects one. The upload endpoint validates the image, size and character name before queuing work. A controlled API regression test verifies accepted and rejected uploads without invoking inference.

    python -m unittest test_api

TripoSR has a model inference implementation in the existing source, but real GPU generation, Blender rigging and the remaining external model integrations need their runtime dependencies and live verification. Developed by Muhammad Taha.

## Local CPU texture verification
Developed by Muhammad Taha. The texture preparation stage now writes actual PNG files with aspect ratio and alpha preserved using Pillow Lanczos resizing, which is a CPU fallback. It no longer returns nonexistent placeholder paths. Optional Blender subdivision now invokes a dedicated script and checks that a GLB was created. The API validation and actual CPU texture-resize tests pass (python -m unittest test_api test_upscaling). Blender and GPU-backed model generation were not exercised on this machine, so complete image-to-rigged-3D generation remains unverified.

## Actual Blender verification
The public source was exercised on a free Linux CPU notebook with Blender 4.3.2 and synthetic humanoid mesh geometry. Actual subdivision generated a 1,666,624-byte GLB and the auto-rigger generated a 315,628-byte FBX with a valid 20-bone hierarchy. To repeat, install trimesh, set BLENDER_EXECUTABLE to a compatible Blender executable, and run python -m unittest test_blender_integration. GPU inference is a separate test and has not yet been verified.

### Optional CPU isosurface fallback
TripoSR's neural model remains GPU-accelerated. If the upstream torchmcubes extension fails to compile, install scikit-image and explicitly run python -c "from pathlib import Path; from backend.backends.triposr_surface import enable_cpu_surface; enable_cpu_surface(Path('TripoSR'))" from the project root. This patches only the local upstream checkout's isosurface import and uses real CPU marching cubes with TripoSR's expected coordinate order. The asymmetric synthetic-volume test and idempotent setup test passed with Python 3.13. Run python -m unittest test_triposr_surface to repeat.

## Hosted portfolio interface

Open https://char3d-pipeline.vercel.app to inspect the synthetic GLB fixture, load your own local GLB, or connect a running Char3D GPU API. Enter the backend HTTPS URL and select Connect. The browser verifies `/health` before enabling generation. A localhost HTTP address also works for local testing. The sample is the synthetic humanoid geometry used for pipeline verification; it is not a neural inference result. The site hosts only the browser interface. A GPU-enabled backend and Blender are required for the full pipeline, and GPU inference verification is still pending.