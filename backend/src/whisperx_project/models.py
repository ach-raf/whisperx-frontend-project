"""Whisper model registry, lookup, and download-status check."""
from __future__ import annotations

from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class ModelInfo:
    key: str
    display: str
    vram_gb: float
    description: str


MODEL_REGISTRY: dict[str, ModelInfo] = {
    "tiny":           ModelInfo("tiny",           "Tiny",            1.0, "Fastest, lowest accuracy"),
    "base":           ModelInfo("base",           "Base",            1.0, "Fast, basic accuracy"),
    "small":          ModelInfo("small",          "Small",           2.0, "Balanced for light hardware"),
    "medium":         ModelInfo("medium",         "Medium",          5.0, "Good accuracy"),
    "large-v1":       ModelInfo("large-v1",       "Large v1",       10.0, "First large model"),
    "large-v2":       ModelInfo("large-v2",       "Large v2",       10.0, "Strong, widely used"),
    "large-v3":       ModelInfo("large-v3",       "Large v3",       10.0, "Latest large model (recommended)"),
    "large-v3-turbo": ModelInfo("large-v3-turbo", "Large v3 Turbo",  6.0, "Fast large model"),
}

DEFAULT_MODEL = "large-v3"


def list_models() -> list[ModelInfo]:
    return list(MODEL_REGISTRY.values())


def get_model(key: str) -> ModelInfo:
    if key not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model '{key}'. Available: {', '.join(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[key]


def is_downloaded(key: str) -> bool:
    """Best-effort check. faster-whisper caches under download_root as
    'models--Systran--faster-whisper-<key>'. load_model is the source of truth
    (download is idempotent) - this is only a UI hint."""
    get_model(key)  # validate
    expected_suffix = f"faster-whisper-{key}".lower()
    asr = config.MODELS_ASR
    if not asr.exists():
        return False
    return any(p.name.lower().endswith(expected_suffix) for p in asr.iterdir())
