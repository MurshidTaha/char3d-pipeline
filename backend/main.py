"""
Character-to-3D Tool — FastAPI backend.

Run on Kaggle T4 behind ngrok, same pattern as your Phase 1/6 setup:

    uvicorn backend.main:app --host 0.0.0.0 --port 8000
    # then: ngrok http 8000

Endpoints:
    POST /jobs                 submit a single generation job (multipart: image + form fields)
    POST /jobs/batch           submit N jobs (per spec: queued sequentially, not parallel)
    GET  /jobs/{job_id}        poll status
    GET  /jobs/{job_id}/download  download the finished .zip
    GET  /config/routing       inspect current routing table
    PUT  /config/routing       update routing table without redeploying (per spec)
"""

import shutil
import zipfile
import tempfile
import io
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from .models import Job, GenerationRequest, OrganismType, StyleMode, PoseHint, BackendChoice
from . import worker
from .config import load_routing_table, save_routing_table

app = FastAPI(title="Character-to-3D Tool")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this once the frontend is served from a fixed origin
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],  # so browser JS can read the download filename
                                              # across origins (frontend page vs ngrok API)
)

UPLOADS_DIR = Path(__file__).parent / "storage" / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def _save_upload(job_id: str, upload: UploadFile) -> Path:
    raw = upload.file.read(20 * 1024 * 1024 + 1)
    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "Reference image exceeds 20 MB.")
    dest = UPLOADS_DIR / f"{job_id}.png"
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.width * image.height > 20_000_000:
                raise HTTPException(413, "Reference image exceeds 20 megapixels.")
            image.convert("RGBA").save(dest, "PNG")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "Provide a valid image.")
    return dest


def make_request(**fields):
    try:
        return GenerationRequest(**fields)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid character name or request.") from exc


@app.post("/jobs")
async def submit_job(
    character_name: str = Form(...),
    character_description: str = Form(...),
    organism_type: OrganismType = Form(...),
    style_mode: StyleMode = Form(...),
    pose_hint: PoseHint = Form(PoseHint.auto),
    backend_override: BackendChoice | None = Form(None),
    quick_preview: bool = Form(False),
    reference_image: UploadFile = File(...),
):
    req = make_request(
        character_name=character_name,
        character_description=character_description,
        organism_type=organism_type,
        style_mode=style_mode,
        pose_hint=pose_hint,
        backend_override=backend_override,
        quick_preview=quick_preview,
    )
    job = Job(request=req)
    job.reference_image_path = str(_save_upload(job.job_id, reference_image))

    worker.enqueue_job(job)
    return {"job_id": job.job_id, "status": job.status}


@app.post("/jobs/batch")
async def submit_batch(
    character_names: list[str] = Form(...),
    character_descriptions: list[str] = Form(...),
    organism_types: list[OrganismType] = Form(...),
    style_modes: list[StyleMode] = Form(...),
    reference_images: list[UploadFile] = File(...),
):
    """
    Batch endpoint — e.g. generate your whole cast (Aryan, Zara, Dadi, Biscuit,
    Mango, Mr. Khan) in one call. Per spec, this queues N jobs sequentially
    given the T4-sharing constraint — it does not run them in parallel.
    """
    lengths = {
        len(character_names), len(character_descriptions),
        len(organism_types), len(style_modes), len(reference_images),
    }
    if len(lengths) != 1:
        raise HTTPException(400, "All batch fields must have the same length (one entry per character).")

    if not character_names or len(character_names)>20:
        raise HTTPException(400, 'Submit between 1 and 20 characters.')
    jobs = []
    try:
        for name, desc, organism, style, image in zip(
            character_names, character_descriptions, organism_types, style_modes, reference_images
        ):
            req = make_request(
                character_name=name,
                character_description=desc,
                organism_type=organism,
                style_mode=style,
            )
            job = Job(request=req)
            job.reference_image_path = str(_save_upload(job.job_id, image))
            jobs.append(job)
    except Exception:
        for job in jobs:
            Path(job.reference_image_path).unlink(missing_ok=True)
        raise

    for job in jobs:
        worker.enqueue_job(job)
    return {"job_ids": [job.job_id for job in jobs]}


@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = worker.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    resp = job.model_dump()
    if job.status == "queued":
        resp["queue_position"] = worker.queue_position(job_id)
    return resp


@app.get("/jobs/{job_id}/download")
async def download_job(job_id: str):
    job = worker.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    if job.status != "complete" or not job.output_zip_path:
        raise HTTPException(409, f"Job not ready (status: {job.status})")
    return FileResponse(
        job.output_zip_path,
        media_type="application/zip",
        filename=f"{job.request.character_name}.zip",
    )


@app.get("/jobs/{job_id}/mesh")
async def get_job_mesh(job_id: str):
    """
    Serves the raw mesh.glb directly (not the full zip) so the frontend's
    embedded three.js viewer can fetch it in one request, without asking
    the user to unzip anything or relying on a third-party viewer site.
    """
    job = worker.get_job(job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    if job.status != "complete":
        raise HTTPException(409, f"Job not ready (status: {job.status})")

    # Fast path: the loose mesh.glb from a fresh (non-cache-hit) run.
    if job.output_glb_path and Path(job.output_glb_path).exists():
        return FileResponse(job.output_glb_path, media_type="model/gltf-binary")

    # Cache-hit path: no loose file was ever written for this Job instance,
    # only the zip. Extract mesh.glb from the zip once and remember the
    # extracted path so subsequent requests hit the fast path above.
    if job.output_zip_path and Path(job.output_zip_path).exists():
        with zipfile.ZipFile(job.output_zip_path) as zf:
            glb_names = [n for n in zf.namelist() if n.endswith("mesh.glb")]
            if not glb_names:
                raise HTTPException(404, "No mesh.glb found inside this job's package")
            extract_dir = Path(tempfile.mkdtemp(prefix=f"char3d_mesh_{job_id}_"))
            extracted_path = Path(zf.extract(glb_names[0], path=extract_dir))
            job.output_glb_path = str(extracted_path)
            return FileResponse(extracted_path, media_type="model/gltf-binary")

    raise HTTPException(404, "No mesh available for this job")


@app.get("/config/routing")
async def get_routing_table():
    return load_routing_table()


@app.put("/config/routing")
async def update_routing_table(table: dict):
    save_routing_table(table)
    return {"status": "updated", "table": table}


@app.get("/health")
async def health():
    return {"status": "ok"}
