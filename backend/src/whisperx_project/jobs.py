"""In-memory transcription job manager: one GPU worker, engine cache, SSE events."""
from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import config, outputs
from .engine import TranscriptionEngine
from .romaji import is_cutlet_available, romanize_result

JOBS_DIR = config.PROJECT_ROOT / "jobs"
TRANSCRIPTS_DIR = config.PROJECT_ROOT / "transcripts"

VALID_STAGES = (
    "queued",
    "loading_model",
    "transcribing",
    "aligning",
    "diarizing",
    "formatting",
    "done",
    "error",
    "cancelled",
)

# Distinct speaker colors are assigned client-side; backend just passes speakers through.


@dataclass
class Job:
    id: str
    audio_path: Path
    original_name: str
    settings: dict
    status: str = "queued"          # queued | running | done | error | cancelled
    stage: str = "queued"
    error: str | None = None
    result: dict | None = None
    created_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _event_queues: list[queue.Queue] = field(default_factory=list)
    _buffer: deque = field(default_factory=deque, repr=False)  # events missed before subscribe

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "id": self.id,
                "status": self.status,
                "stage": self.stage,
                "error": self.error,
                "original_name": self.original_name,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "has_result": self.result is not None,
                "language": self.result.get("language") if self.result else None,
                "duration": self.result.get("duration") if self.result else None,
                "n_segments": len(self.result["segments"]) if self.result else 0,
            }

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._lock:
            for ev in self._buffer:
                q.put(ev)
            self._event_queues.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._event_queues:
                self._event_queues.remove(q)

    def _emit(self, event: dict) -> None:
        with self._lock:
            self._buffer.append(event)
            for q in self._event_queues:
                q.put(event)

    def set_stage(self, stage: str) -> None:
        with self._lock:
            self.stage = stage
            if stage in ("done", "error", "cancelled"):
                self.status = stage
            elif stage != "queued":
                self.status = "running"
        self._emit({"type": "stage", "stage": stage, "ts": time.time()})


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._engines: dict[tuple, TranscriptionEngine] = {}
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    # --- public API ---
    def create(self, audio_path: Path, original_name: str, settings: dict) -> Job:
        job = Job(
            id=uuid.uuid4().hex[:12],
            audio_path=audio_path,
            original_name=original_name,
            settings=settings,
            created_at=time.time(),
        )
        with self._lock:
            self._jobs[job.id] = job
        self._queue.put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def transcript(self, job_id: str) -> dict | None:
        job = self.get(job_id)
        if not job or not job.result:
            return None
        result = job.result
        settings = job.settings
        limits = dict(
            max_chars_per_line=settings.get("max_chars_per_line", 42),
            max_lines=settings.get("max_lines", 2),
            max_duration=settings.get("max_duration", 7.0),
        )
        cues = outputs.build_cues(result, resegment=None, **limits)
        romaji = (
            outputs.romaji_cues(result, **limits)
            if outputs._resolve_romaji(settings.get("romaji"), result)
            else []
        )
        speakers = sorted(
            {c["speaker"] for c in cues if c.get("speaker")} | {s.get("speaker") for s in result["segments"] if s.get("speaker")} | set()
        )
        speakers = [s for s in speakers if s]
        confidences = [s.get("confidence") for s in result["segments"] if s.get("confidence") is not None]
        avg_conf = round(sum(confidences) / len(confidences), 3) if confidences else None
        return {
            "id": job.id,
            "original_name": job.original_name,
            "language": result["language"],
            "duration": result["duration"],
            "diarized": result["diarized"],
            "model": result["model"],
            "speakers": speakers,
            "avg_confidence": avg_conf,
            "segments": result["segments"],
            "cues": cues,
            "romaji_cues": romaji,
        }

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job:
            return False
        with job._lock:
            if job.status in ("queued",):
                job.status = "cancelled"
                job.stage = "cancelled"
                job.finished_at = time.time()
                job._emit({"type": "stage", "stage": "cancelled", "ts": time.time()})
                return True
        return False  # running jobs can't be hard-cancelled mid-GPU; UI offers abandon

    def delete(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job:
            return False
        try:
            if job.audio_path.exists():
                job.audio_path.unlink()
        except OSError:
            pass
        with self._lock:
            self._jobs.pop(job_id, None)
        return True

    def _persist_result(self, job: Job) -> None:
        """Write all formats to disk so a finished result survives a server
        restart / reload. Best-effort: a persistence failure must never fail
        the job itself — the result stays available in memory either way."""
        result = job.result
        if not result:
            return
        try:
            TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
            s = job.settings
            seg = dict(
                max_chars_per_line=s.get("max_chars_per_line", 42),
                max_lines=s.get("max_lines", 2),
                max_duration=s.get("max_duration", 7.0),
            )
            (TRANSCRIPTS_DIR / f"{job.id}.srt").write_text(outputs.to_srt(result, resegment=None, **seg), encoding="utf-8")
            (TRANSCRIPTS_DIR / f"{job.id}.vtt").write_text(outputs.to_vtt(result, resegment=None, **seg), encoding="utf-8")
            (TRANSCRIPTS_DIR / f"{job.id}.txt").write_text(outputs.to_txt(result), encoding="utf-8")
            (TRANSCRIPTS_DIR / f"{job.id}.json").write_text(outputs.to_json(result), encoding="utf-8")
            if outputs._resolve_romaji(s.get("romaji"), result) and is_cutlet_available():
                try:
                    (TRANSCRIPTS_DIR / f"{job.id}.romaji.srt").write_text(
                        outputs.to_srt(romanize_result(result), resegment=True, **seg),
                        encoding="utf-8",
                    )
                except Exception:
                    traceback.print_exc()
        except Exception:
            traceback.print_exc()

    # --- worker ---
    def _engine_key(self, s: dict) -> tuple:
        return (
            s.get("model"),
            s.get("device"),
            s.get("compute_type"),
            bool(s.get("diarize")),
            bool(s.get("align")),
            s.get("language"),
        )

    def _get_engine(self, s: dict, job: Job) -> TranscriptionEngine:
        key = self._engine_key(s)
        eng = self._engines.get(key)
        if eng is not None:
            return eng
        job.set_stage("loading_model")
        eng = TranscriptionEngine(
            model=s["model"],
            device=s.get("device") or None,
            compute_type=s.get("compute_type") or None,
            language=s.get("language") or None,
            diarize=bool(s.get("diarize")),
            align=bool(s.get("align")),
        )
        self._engines[key] = eng
        return eng

    def _run(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            job = self.get(job_id)
            if job is None or job.status == "cancelled":
                continue
            job.started_at = time.time()
            job.set_stage("loading_model")
            try:
                engine = self._get_engine(job.settings, job)
                result = engine.transcribe(
                    job.audio_path,
                    min_speakers=job.settings.get("min_speakers") or None,
                    max_speakers=job.settings.get("max_speakers") or None,
                    on_stage=lambda stage: job.set_stage(stage),
                )
                if job.status == "cancelled":
                    continue
                job.set_stage("formatting")
                with job._lock:
                    job.result = result
                    job.finished_at = time.time()
                self._persist_result(job)
                job.set_stage("done")
            except Exception as exc:  # surface to UI, keep worker alive
                with job._lock:
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.finished_at = time.time()
                job.set_stage("error")
                traceback.print_exc()


# Process-wide singleton (one worker thread, shared engine cache).
manager = JobManager()
