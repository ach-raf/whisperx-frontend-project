"""Paths, HF-token loading, and device/compute defaults."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# triton has no Windows build, so torch's flop-counter emits a WARNING log
# ("triton not found; flop counting will not work"). It's routed through
# libtorch's C++ glog sink, so silence it two ways:
#   - TORCH_CPP_LOG_LEVEL=ERROR must be set before torch loads (C++ init reads it)
#   - a root-logger filter catches it if it surfaces via Python logging
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")

# torch.utils.flop_counter logs "triton not found; flop counting will not work"
# at WARNING when the module imports (triton is Linux-only, so it always fires
# on Windows). getLogger returns the same object flop_counter.py uses, so setting
# its level to ERROR here — before `import torch` (which runs when engine imports
# whisperx) — drops the record at the source.
logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)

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
