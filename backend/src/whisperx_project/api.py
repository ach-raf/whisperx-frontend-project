"""FastAPI app over the WhisperX engine + job manager.

Run (from backend/, with the venv — NOT uv):
    .venv/Scripts/python.exe -m uvicorn whisperx_project.api:app --reload --port 8000
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from sse_starlette.sse import EventSourceResponse

from . import config, models, outputs
from .jobs import JOBS_DIR, manager
from .romaji import is_cutlet_available, romanize_result

ALLOWED_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".mp4", ".mkv", ".mov", ".webm"}


def _romaji_choice(raw: str) -> bool | None:
    """Form value -> resolver input: 'auto' -> None (on for ja); truthy -> True; else False."""
    s = (raw or "").strip().lower()
    if s in ("", "auto", "none", "null"):
        return None
    return s in ("true", "1", "on", "yes")

app = FastAPI(title="WhisperX Studio", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    token = config.load_hf_token()
    device = config.detect_device("cuda")
    return {
        "device": device,
        "cuda_available": device == "cuda",
        "diarization_available": bool(token),
        "default_model": models.DEFAULT_MODEL,
    }


@router.get("/models")
def list_models() -> dict:
    return {
        "default": models.DEFAULT_MODEL,
        "models": [
            {
                "key": m.key,
                "display": m.display,
                "vram_gb": m.vram_gb,
                "description": m.description,
                "downloaded": models.is_downloaded(m.key),
            }
            for m in models.list_models()
        ],
    }


@router.post("/jobs")
async def create_job(
    file: UploadFile = File(...),
    model: str = Form(models.DEFAULT_MODEL),
    language: str = Form("auto"),
    device: str = Form(None),
    compute_type: str = Form(None),
    diarize: bool = Form(True),
    align: bool = Form(True),
    min_speakers: int = Form(None),
    max_speakers: int = Form(None),
    max_chars_per_line: int = Form(42),
    max_lines: int = Form(2),
    max_duration: float = Form(7.0),
    batch_size: int = Form(16),
    romaji: str = Form("auto"),
) -> dict:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(415, f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTS)}")
    try:
        models.get_model(model)
    except KeyError as exc:
        raise HTTPException(400, str(exc))

    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    data = await file.read()
    # Write the upload to a unique path BEFORE queueing the job. The worker
    # picks the job up the instant it's queued, so the audio_path it reads must
    # already be valid — never reassign it after create().
    audio_path = JOBS_DIR / f"upload_{uuid.uuid4().hex}{ext}"
    audio_path.write_bytes(data)
    job = manager.create(
        audio_path=audio_path,
        original_name=file.filename or "audio",
        settings={
            "model": model,
            "language": None if language in ("", "auto") else language,
            "device": device or None,
            "compute_type": compute_type or None,
            "diarize": diarize and config.load_hf_token() is not None,
            "align": align,
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
            "max_chars_per_line": max_chars_per_line,
            "max_lines": max_lines,
            "max_duration": max_duration,
            "batch_size": batch_size,
            "romaji": _romaji_choice(romaji),
        },
    )
    return {"jobId": job.id}


@router.get("/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    job = manager.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job.snapshot()


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: str):
    job = manager.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    q = job.subscribe()

    async def event_gen():
        try:
            # immediate snapshot so late subscribers don't miss state
            yield {"event": "snapshot", "data": json.dumps(job.snapshot())}
            while True:
                try:
                    ev = q.get(timeout=15.0)
                except Exception:
                    yield {"event": "ping", "data": str(int(time.time()))}
                    continue
                yield {"event": ev.get("type", "message"), "data": json.dumps(ev)}
                snap = job.snapshot()
                if snap["status"] in ("done", "error", "cancelled"):
                    break
        finally:
            job.unsubscribe(q)

    return EventSourceResponse(event_gen())


@router.get("/jobs/{job_id}/transcript")
def job_transcript(job_id: str) -> dict:
    out = manager.transcript(job_id)
    if out is None:
        job = manager.get(job_id)
        if not job:
            raise HTTPException(404, "job not found")
        raise HTTPException(409, f"job is {job.snapshot()['status']} (no transcript yet)")
    return out


@router.get("/jobs/{job_id}/audio")
def job_audio(job_id: str):
    job = manager.get(job_id)
    if not job or not job.audio_path.exists():
        raise HTTPException(404, "audio not found")
    return FileResponse(job.audio_path, media_type="application/octet-stream")


@router.get("/jobs/{job_id}/download")
def job_download(job_id: str, fmt: str = Query("srt"), romaji: bool = Query(False)):
    job = manager.get(job_id)
    if not job or not job.result:
        raise HTTPException(404, "result not available")
    result = job.result
    s = job.settings
    base = Path(job.original_name).stem or "transcript"
    limits = dict(
        max_chars_per_line=s.get("max_chars_per_line", 42),
        max_lines=s.get("max_lines", 2),
        max_duration=s.get("max_duration", 7.0),
    )
    if romaji:
        # romaji is Latin text -> always re-segmented (wrapped)
        if not is_cutlet_available():
            raise HTTPException(
                409, "romaji unavailable: install cutlet fugashi unidic && python -m unidic download"
            )
        try:
            result = romanize_result(result)
        except Exception as exc:
            raise HTTPException(409, f"romaji failed: {exc}")
        base = f"{base}.romaji"
        seg: bool | None = True
    else:
        seg = None  # auto: raw cues for spaceless ja/zh, re-segmented otherwise
    if fmt == "srt":
        body = outputs.to_srt(result, resegment=seg, **limits)
        return PlainTextResponse(body, headers={"Content-Disposition": f'attachment; filename="{base}.srt"'})
    if fmt == "vtt":
        body = outputs.to_vtt(result, resegment=seg, **limits)
        return PlainTextResponse(body, headers={"Content-Disposition": f'attachment; filename="{base}.vtt"'})
    if fmt == "txt":
        body = outputs.to_txt(result)
        return PlainTextResponse(body, headers={"Content-Disposition": f'attachment; filename="{base}.txt"'})
    if fmt == "json":
        body = outputs.to_json(result)
        return PlainTextResponse(body, media_type="application/json",
                                 headers={"Content-Disposition": f'attachment; filename="{base}.json"'})
    raise HTTPException(400, f"unknown fmt '{fmt}'. Use srt|vtt|txt|json.")


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    if not manager.delete(job_id):
        raise HTTPException(404, "job not found")
    return {"deleted": job_id}


app.include_router(router)
