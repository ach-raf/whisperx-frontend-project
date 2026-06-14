"""Paths, HF-token loading, and device/compute defaults."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_ASR = MODELS_DIR / "asr"
MODELS_HF = MODELS_DIR / "hf"
TRANSCRIPTS_DIR = PROJECT_ROOT / "transcripts"

for _p in (MODELS_DIR, MODELS_ASR, MODELS_HF, TRANSCRIPTS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Cache alignment (wav2vec2) + diarization (pyannote) models under models/hf.
os.environ.setdefault("HF_HOME", str(MODELS_HF))

load_dotenv(PROJECT_ROOT / ".env")


def load_hf_token() -> str | None:
    return os.getenv("hf_token_read_only")


def detect_device(prefer: str = "cuda") -> str:
    if prefer == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def default_compute_type(device: str) -> str:
    return "float16" if device == "cuda" else "int8"
