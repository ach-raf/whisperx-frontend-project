# WhisperX Transcriber Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A clean, decoupled WhisperX backend package (`whisperx_project`) that transcribes audio to SRT + JSON (with per-word and per-segment confidence) and speaker diarization, driven by a CLI (flags + interactive fallback) and a thin Streamlit test harness, with all models cached under a local `models/` folder.

**Architecture:** A `TranscriptionEngine` class is the only module that imports the `whisperx` library; it loads the ASR model once and transcribes many files. Pure helpers (`config`, `models`, `outputs`) are fully unit-tested. CLI and Streamlit are thin consumers that take plain types and get plain dicts back — neither imports `whisperx`.

**Tech Stack:** Python 3.12, uv, whisperx (faster-whisper + CTranslate2 + pyannote), torch CUDA 12.8, python-dotenv, Streamlit (optional extra), pytest.

**Reference spec:** `docs/superpowers/specs/2026-06-14-whisperx-transcriber-design.md`

---

## File Map

| File | Responsibility |
|---|---|
| `pyproject.toml` (modify) | Rename project, declare deps, CUDA torch index, build backend, scripts, extras |
| `.gitignore` (create) | Exclude `.venv/`, `models/`, `transcripts/`, `.env`, caches |
| `src/whisperx_project/__init__.py` (create) | Package marker, `__version__` |
| `src/whisperx_project/__main__.py` (create) | `python -m whisperx_project` entry → `cli.main()` |
| `src/whisperx_project/config.py` (create) | Paths, HF token loader, device/compute defaults |
| `src/whisperx_project/outputs.py` (create) | Pure SRT/JSON formatters + timestamp/confidence helpers |
| `src/whisperx_project/models.py` (create) | Model registry, lookup, download-status check |
| `src/whisperx_project/engine.py` (create) | `TranscriptionEngine` — the whisperx pipeline |
| `src/whisperx_project/cli.py` (create) | argparse + interactive prompts |
| `src/whisperx_project/ui.py` (create) | Streamlit test harness |
| `tests/test_config.py` (create) | config unit tests |
| `tests/test_outputs.py` (create) | SRT/JSON formatter unit tests |
| `tests/test_models.py` (create) | registry unit tests |
| `tests/test_cli.py` (create) | parser + prompt unit tests |
| `README.md` (modify) | Usage docs |

---

## Task 1: Project scaffolding, dependencies, git

**Files:**
- Modify: `pyproject.toml`
- Create: `.gitignore`, `src/whisperx_project/__init__.py`, `src/whisperx_project/__main__.py`
- Delete: `hello.py`

- [ ] **Step 1: Initialize git and create `.gitignore` before any commit (`.env` holds a secret)**

Create `c:\tools\whisperx_project\.gitignore`:

```gitignore
# Secrets — never commit
.env

# Virtualenv
.venv/

# Model + output caches (large, regenerable)
models/
transcripts/

# Python
__pycache__/
*.py[cod]
.pytest_cache/
*.egg-info/
build/
dist/
```

Run:

```bash
cd c:/tools/whisperx_project
git init
git add .gitignore
git commit -m "chore: gitignore (protect .env, ignore models/transcripts)"
```

- [ ] **Step 2: Rewrite `pyproject.toml`**

Replace the entire contents of `c:\tools\whisperx_project\pyproject.toml` with:

```toml
[project]
name = "whisperx-project"
version = "0.1.0"
description = "Clean WhisperX backend with CLI and Streamlit test UI."
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "whisperx",
    "python-dotenv",
    "torch>=2.7.1",
]

[project.optional-dependencies]
ui = ["streamlit"]
dev = ["pytest"]

[project.scripts]
whisperx-transcribe = "whisperx_project.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/whisperx_project"]

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
```

- [ ] **Step 3: Delete the uv scaffold `hello.py`**

```bash
rm c:/tools/whisperx_project/hello.py
```

- [ ] **Step 4: Create the package skeleton (must exist BEFORE `uv sync` so hatchling can build the project)**

Create `c:\tools\whisperx_project\src\whisperx_project\__init__.py`:

```python
"""Clean WhisperX transcription backend."""
__version__ = "0.1.0"
```

Create `c:\tools\whisperx_project\src\whisperx_project\__main__.py`:

```python
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 5: Create a placeholder `cli.py` so `__main__` imports cleanly (real CLI lands in Task 6)**

Create `c:\tools\whisperx_project\src\whisperx_project\cli.py`:

```python
def main(argv=None) -> int:
    print("whisperx-project: not yet implemented")
    return 0
```

- [ ] **Step 6: Sync dependencies**

This downloads the CUDA torch wheel (~2.5 GB) plus whisperx + faster-whisper + pyannote. Expect several minutes.

```bash
cd c:/tools/whisperx_project
uv sync --extra dev
```

Expected: completes with the project installed in editable mode and a resolved `uv.lock`.

- [ ] **Step 7: Verify GPU torch (the one risky step)**

```bash
uv run python -c "import torch; print('cuda', torch.cuda.is_available(), torch.version.cuda)"
```

Expected: `cuda True 12.8` (or a 12.x CUDA string). If it prints `False`, torch's CPU build was resolved. Remediation:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 --reinstall
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Re-run until `True`. If it stays `False`, confirm the NVIDIA driver supports CUDA 12.8 (`nvidia-smi` shows `Driver Version: 596.49` — sufficient).

- [ ] **Step 8: Verify whisperx imports**

```bash
uv run python -c "import whisperx; print('whisperx ok')"
```

Expected: `whisperx ok`.

- [ ] **Step 9: Commit**

```bash
cd c:/tools/whisperx_project
git add pyproject.toml uv.lock src/ README.md
git commit -m "chore: rename project, add whisperx + CUDA torch deps, package skeleton"
```

---

## Task 2: Config module (TDD)

**Files:**
- Create: `src/whisperx_project/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Create `c:\tools\whisperx_project\tests\test_config.py`:

```python
from whisperx_project import config


def test_paths_exist():
    assert config.PROJECT_ROOT.exists()
    assert config.MODELS_DIR.exists()
    assert config.MODELS_ASR.exists()
    assert config.MODELS_HF.exists()
    assert config.TRANSCRIPTS_DIR.exists()


def test_models_asr_under_models():
    assert config.MODELS_ASR.parent == config.MODELS_DIR
    assert config.MODELS_HF.parent == config.MODELS_DIR


def test_default_compute_type():
    assert config.default_compute_type("cuda") == "float16"
    assert config.default_compute_type("cpu") == "int8"


def test_detect_device_cpu_explicit():
    assert config.detect_device("cpu") == "cpu"


def test_load_hf_token(monkeypatch):
    monkeypatch.setenv("hf_token_read_only", "hf_test123")
    assert config.load_hf_token() == "hf_test123"


def test_load_hf_token_missing(monkeypatch):
    monkeypatch.delenv("hf_token_read_only", raising=False)
    assert config.load_hf_token() is None
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd c:/tools/whisperx_project
uv run pytest tests/test_config.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'whisperx_project.config'`.

- [ ] **Step 3: Write the implementation**

Create `c:\tools\whisperx_project\src\whisperx_project\config.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
cd c:/tools/whisperx_project
uv run pytest tests/test_config.py -v
```

Expected: PASS — 6 passed.

- [ ] **Step 5: Commit**

```bash
cd c:/tools/whisperx_project
git add src/whisperx_project/config.py tests/test_config.py
git commit -m "feat(config): paths, HF-token loader, device/compute defaults"
```

---

## Task 3: Output formatters (TDD — pure functions)

**Files:**
- Create: `src/whisperx_project/outputs.py`
- Test: `tests/test_outputs.py`

- [ ] **Step 1: Write the failing tests**

Create `c:\tools\whisperx_project\tests\test_outputs.py`:

```python
import json

import pytest

from whisperx_project import outputs


@pytest.fixture
def sample_result():
    return {
        "audio": "clip.wav",
        "language": "en",
        "model": "large-v3",
        "diarized": True,
        "duration": 2.51,
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 2.51,
                "text": "Hello world.",
                "speaker": "SPEAKER_00",
                "confidence": 0.94,
                "words": [
                    {"word": "Hello", "start": 0.0, "end": 0.5, "score": 0.97, "speaker": "SPEAKER_00"},
                    {"word": "world.", "start": 0.6, "end": 2.51, "score": 0.91, "speaker": "SPEAKER_00"},
                ],
            }
        ],
    }


def test_format_ts_zero():
    assert outputs.format_ts(0.0) == "00:00:00,000"


def test_format_ts_minutes():
    assert outputs.format_ts(3661.5) == "01:01:01,500"


def test_format_ts_negative_clamped():
    assert outputs.format_ts(-5.0) == "00:00:00,000"


def test_segment_confidence_mean():
    assert outputs.segment_confidence([{"score": 0.90}, {"score": 0.50}]) == pytest.approx(0.70)


def test_segment_confidence_empty():
    assert outputs.segment_confidence([]) is None


def test_segment_confidence_no_scores():
    assert outputs.segment_confidence([{"word": "x"}]) is None


def test_to_srt_diarized(sample_result):
    srt = outputs.to_srt(sample_result)
    assert srt == "1\n00:00:00,000 --> 00:00:02,510\n[SPEAKER_00] Hello world.\n"


def test_to_srt_no_speaker():
    result = {"segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hi.", "speaker": None, "words": []}]}
    assert outputs.to_srt(result) == "1\n00:00:00,000 --> 00:00:01,000\nHi.\n"


def test_to_srt_empty():
    assert outputs.to_srt({"segments": []}) == ""


def test_to_srt_multi_segment_indexing():
    result = {"segments": [
        {"start": 0.0, "end": 1.0, "text": "a", "speaker": None, "words": []},
        {"start": 1.0, "end": 2.0, "text": "b", "speaker": None, "words": []},
    ]}
    srt = outputs.to_srt(result)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,000\na\n\n2\n00:00:01,000 --> 00:00:02,000\nb\n")


def test_to_json_roundtrip(sample_result):
    parsed = json.loads(outputs.to_json(sample_result))
    assert parsed["language"] == "en"
    assert parsed["segments"][0]["confidence"] == 0.94


def test_to_json_ensure_ascii_not_escaped(sample_result):
    result = {**sample_result, "segments": [{**sample_result["segments"][0], "text": "café résumé"}]}
    assert "café" in outputs.to_json(result)


def test_write_outputs(tmp_path, sample_result):
    base = tmp_path / "clip"
    srt_path, json_path = outputs.write_outputs(sample_result, base)
    assert srt_path == base.with_suffix(".srt")
    assert json_path == base.with_suffix(".json")
    assert srt_path.exists() and json_path.exists()
    assert "00:00:00,000" in srt_path.read_text(encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))["language"] == "en"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd c:/tools/whisperx_project
uv run pytest tests/test_outputs.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'whisperx_project.outputs'`.

- [ ] **Step 3: Write the implementation**

Create `c:\tools\whisperx_project\src\whisperx_project\outputs.py`:

```python
"""Pure SRT/JSON formatters. No whisperx import, no I/O side effects in formatters."""
from __future__ import annotations

import json
from pathlib import Path


def format_ts(seconds: float | None) -> str:
    """Seconds -> SRT timestamp 'HH:MM:SS,mmm'. Negative/None clamped to zero."""
    if seconds is None or seconds < 0:
        seconds = 0.0
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def segment_confidence(words: list[dict]) -> float | None:
    """Mean of word 'score' values; None if no scored words."""
    scores = [w.get("score") for w in words if w.get("score") is not None]
    if not scores:
        return None
    return sum(scores) / len(scores)


def to_srt(result: dict) -> str:
    cues = []
    for index, seg in enumerate(result.get("segments", []), start=1):
        start = format_ts(seg.get("start", 0.0))
        end = format_ts(seg.get("end", 0.0))
        speaker = seg.get("speaker")
        text = (seg.get("text") or "").strip()
        if speaker:
            text = f"[{speaker}] {text}" if text else f"[{speaker}]"
        cues.append(f"{index}\n{start} --> {end}\n{text}")
    return "\n\n".join(cues) + ("\n" if cues else "")


def to_json(result: dict) -> str:
    return json.dumps(result, indent=2, ensure_ascii=False)


def write_outputs(result: dict, base_path: str | Path) -> tuple[Path, Path]:
    """Write <base>.srt and <base>.json. Returns (srt_path, json_path)."""
    base = Path(base_path)
    srt_path = base.with_suffix(".srt")
    json_path = base.with_suffix(".json")
    srt_path.write_text(to_srt(result), encoding="utf-8")
    json_path.write_text(to_json(result), encoding="utf-8")
    return srt_path, json_path
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd c:/tools/whisperx_project
uv run pytest tests/test_outputs.py -v
```

Expected: PASS — 12 passed.

- [ ] **Step 5: Commit**

```bash
cd c:/tools/whisperx_project
git add src/whisperx_project/outputs.py tests/test_outputs.py
git commit -m "feat(outputs): pure SRT/JSON formatters with confidence + timestamp helpers"
```

---

## Task 4: Model registry (TDD)

**Files:**
- Create: `src/whisperx_project/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: Write the failing tests**

Create `c:\tools\whisperx_project\tests\test_models.py`:

```python
import pytest

from whisperx_project import models


def test_registry_has_all_eight():
    expected = {"tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3", "large-v3-turbo"}
    assert set(models.MODEL_REGISTRY) == expected


def test_default_model_exists():
    assert models.DEFAULT_MODEL in models.MODEL_REGISTRY


def test_list_models_count():
    infos = models.list_models()
    assert len(infos) == 8
    assert all(isinstance(i, models.ModelInfo) for i in infos)


def test_get_model_valid():
    assert models.get_model("large-v3").key == "large-v3"


def test_get_model_invalid():
    with pytest.raises(KeyError):
        models.get_model("nope")


def test_is_downloaded_validates_key():
    with pytest.raises(KeyError):
        models.is_downloaded("nope")
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd c:/tools/whisperx_project
uv run pytest tests/test_models.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'whisperx_project.models'`.

- [ ] **Step 3: Write the implementation**

Create `c:\tools\whisperx_project\src\whisperx_project\models.py`:

```python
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
    "tiny":           ModelInfo("tiny",           "Tiny",          1.0, "Fastest, lowest accuracy"),
    "base":           ModelInfo("base",           "Base",          1.0, "Fast, basic accuracy"),
    "small":          ModelInfo("small",          "Small",         2.0, "Balanced for light hardware"),
    "medium":         ModelInfo("medium",         "Medium",        5.0, "Good accuracy"),
    "large-v1":       ModelInfo("large-v1",       "Large v1",     10.0, "First large model"),
    "large-v2":       ModelInfo("large-v2",       "Large v2",     10.0, "Strong, widely used"),
    "large-v3":       ModelInfo("large-v3",       "Large v3",     10.0, "Latest large model (recommended)"),
    "large-v3-turbo": ModelInfo("large-v3-turbo", "Large v3 Turbo", 6.0, "Fast large model"),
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
    (download is idempotent) — this is only a UI hint."""
    get_model(key)  # validate
    expected_suffix = f"faster-whisper-{key}".lower()
    asr = config.MODELS_ASR
    if not asr.exists():
        return False
    return any(p.name.lower().endswith(expected_suffix) for p in asr.iterdir())
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd c:/tools/whisperx_project
uv run pytest tests/test_models.py -v
```

Expected: PASS — 6 passed.

- [ ] **Step 5: Run the whole suite so far**

```bash
cd c:/tools/whisperx_project
uv run pytest -v
```

Expected: PASS — all tests green (config + outputs + models).

- [ ] **Step 6: Commit**

```bash
cd c:/tools/whisperx_project
git add src/whisperx_project/models.py tests/test_models.py
git commit -m "feat(models): model registry, lookup, download-status heuristic"
```

---

## Task 5: TranscriptionEngine (integration layer)

This module is the only place that imports `whisperx`. It is **not** unit-tested with real audio (GPU + multi-GB downloads are slow/flaky). It is exercised end-to-end by the Task 8 smoke test. The pure logic it depends on (outputs, config, models) is already covered.

**Files:**
- Create: `src/whisperx_project/engine.py`

- [ ] **Step 1: Write the implementation**

Create `c:\tools\whisperx_project\src\whisperx_project\engine.py`:

```python
"""TranscriptionEngine: the whisperx pipeline. Only this module imports whisperx."""
from __future__ import annotations

import warnings
from pathlib import Path

import whisperx

from . import config, models, outputs


class TranscriptionEngine:
    """Load an ASR model once, transcribe many files.

    Takes plain Python types; returns a plain dict. Knows nothing about the
    CLI or Streamlit.
    """

    def __init__(
        self,
        model: str = models.DEFAULT_MODEL,
        *,
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = None,
        diarize: bool = True,
        align: bool = True,
        batch_size: int = 16,
        hf_token: str | None = None,
    ):
        models.get_model(model)  # validate up front
        self.model_key = model
        self.device = device or config.detect_device("cuda")
        self.compute_type = compute_type or config.default_compute_type(self.device)
        self.language = None if language in (None, "", "auto") else language
        self.diarize = diarize
        self.align = align
        self.batch_size = batch_size
        self.hf_token = hf_token if hf_token is not None else config.load_hf_token()

        if self.diarize and not self.hf_token:
            raise RuntimeError(
                "Diarization requires an HF token. Set hf_token_read_only in .env, "
                "pass hf_token=..., or construct with diarize=False."
            )

        self._asr = whisperx.load_model(
            self.model_key,
            self.device,
            compute_type=self.compute_type,
            download_root=str(config.MODELS_ASR),
        )
        self._align_model = None
        self._align_meta = None

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> dict:
        audio = whisperx.load_audio(str(audio_path))
        result = self._asr.transcribe(
            audio, batch_size=self.batch_size, language=self.language
        )
        language = result.get("language", self.language or "unknown")

        if self.align:
            self._maybe_load_align(language)
            if self._align_model is not None:
                result = whisperx.align(
                    result["segments"],
                    self._align_model,
                    self._align_meta,
                    audio,
                    self.device,
                    return_char_alignments=False,
                )
                result["language"] = language

        if self.diarize:
            from whisperx.diarize import DiarizationPipeline

            diarize_pipeline = DiarizationPipeline(token=self.hf_token, device=self.device)
            diar_segments = diarize_pipeline(
                audio, min_speakers=min_speakers, max_speakers=max_speakers
            )
            result = whisperx.assign_word_speakers(diar_segments, result)

        segments = self._normalize(result.get("segments", []))
        duration = max((s.get("end") or 0.0 for s in segments), default=0.0)

        return {
            "audio": str(audio_path),
            "language": language,
            "model": self.model_key,
            "diarized": self.diarize,
            "duration": round(float(duration), 3),
            "segments": segments,
        }

    def _maybe_load_align(self, language: str) -> None:
        if self._align_model is not None:
            return
        try:
            self._align_model, self._align_meta = whisperx.load_align_model(
                language_code=language, device=self.device
            )
        except Exception as exc:  # no default align model for this language
            self._align_model = None
            self._align_meta = None
            warnings.warn(
                f"Could not load alignment model for '{language}': {exc}. "
                "Skipping alignment (segment-level only)."
            )

    @staticmethod
    def _normalize(segments: list[dict]) -> list[dict]:
        out = []
        for index, seg in enumerate(segments):
            words = [
                {
                    "word": w.get("word", w.get("text", "")),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "score": w.get("score"),
                    "speaker": w.get("speaker"),
                }
                for w in (seg.get("words") or [])
            ]
            out.append(
                {
                    "id": seg.get("id", index),
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                    "text": (seg.get("text") or "").strip(),
                    "speaker": seg.get("speaker"),
                    "confidence": outputs.segment_confidence(words),
                    "words": words,
                }
            )
        return out
```

- [ ] **Step 2: Verify it imports cleanly (no model load yet)**

```bash
cd c:/tools/whisperx_project
uv run python -c "from whisperx_project.engine import TranscriptionEngine; print('engine import ok')"
```

Expected: `engine import ok`.

- [ ] **Step 3: Commit**

```bash
cd c:/tools/whisperx_project
git add src/whisperx_project/engine.py
git commit -m "feat(engine): TranscriptionEngine wraps whisperx load->align->diarize->normalize"
```

---

## Task 6: CLI (TDD for parser + prompts)

**Files:**
- Modify: `src/whisperx_project/cli.py` (replace placeholder)
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests**

Create `c:\tools\whisperx_project\tests\test_cli.py`:

```python
from whisperx_project import cli


def test_parser_parses_flags():
    ns = cli.build_parser().parse_args(
        ["clip.wav", "--model", "large-v3", "--language", "en", "--no-diarize", "--batch-size", "8"]
    )
    assert ns.audio == "clip.wav"
    assert ns.model == "large-v3"
    assert ns.language == "en"
    assert ns.no_diarize is True
    assert ns.batch_size == 8


def test_parser_rejects_unknown_model():
    import pytest

    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["clip.wav", "--model", "bogus"])


def test_prompt_language_default_auto(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")
    assert cli.prompt_language() == "auto"


def test_prompt_language_code_lowercased(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "EN")
    assert cli.prompt_language() == "en"


def test_prompt_model_default(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")
    assert cli.prompt_model() == "large-v3"


def test_prompt_model_pick(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "1")
    assert cli.prompt_model() == "tiny"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd c:/tools/whisperx_project
uv run pytest tests/test_cli.py -v
```

Expected: FAIL — `AttributeError: module ... has no attribute 'build_parser'`.

- [ ] **Step 3: Write the implementation (replace the placeholder)**

Replace the entire contents of `c:\tools\whisperx_project\src\whisperx_project\cli.py` with:

```python
"""CLI: argparse flags with interactive fallback for model/language."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config, models, outputs
from .engine import TranscriptionEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisperx-transcribe",
        description="Transcribe audio with WhisperX -> SRT + JSON.",
    )
    parser.add_argument("audio", nargs="?", help="Path to audio/video file.")
    parser.add_argument("--model", choices=list(models.MODEL_REGISTRY), help="Whisper model.")
    parser.add_argument("--language", help="ISO code (e.g. en), 'auto', or omit to prompt.")
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument("--compute-type")
    parser.add_argument("--no-diarize", action="store_true", help="Disable speaker diarization.")
    parser.add_argument("--no-align", action="store_true", help="Disable word alignment.")
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", default=str(config.TRANSCRIPTS_DIR))
    return parser


def prompt_model(input_fn=None) -> str:
    # Resolve input lazily so tests can monkeypatch builtins.input.
    if input_fn is None:
        input_fn = input
    items = models.list_models()
    default_index = list(models.MODEL_REGISTRY).index(models.DEFAULT_MODEL) + 1
    print("Available models:")
    for i, m in enumerate(items, 1):
        status = "downloaded" if models.is_downloaded(m.key) else f"~{m.vram_gb:g} GB download"
        print(f"  {i:>2}. {m.display:<16} [{status}] {m.description}")
    while True:
        raw = input_fn(f"Select model [1-{len(items)}, default {default_index}]: ").strip()
        if not raw:
            return items[default_index - 1].key
        if raw.isdigit() and 1 <= int(raw) <= len(items):
            return items[int(raw) - 1].key
        print(f"  Please enter a number 1-{len(items)}.")


def prompt_language(input_fn=None) -> str:
    if input_fn is None:
        input_fn = input
    answer = input_fn("Language [Enter=auto-detect, or ISO code like 'en']: ").strip()
    return answer.lower() or "auto"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not args.audio:
        build_parser().print_help(sys.stderr)
        return 2

    model = args.model or prompt_model()
    language = args.language
    if language is None:
        language = prompt_language()
    language = None if language.lower() in ("", "auto") else language.lower()

    engine = TranscriptionEngine(
        model=model,
        device=args.device,
        compute_type=args.compute_type,
        language=language,
        diarize=not args.no_diarize,
        align=not args.no_align,
        batch_size=args.batch_size,
    )
    print(
        f"Transcribing {args.audio} with {model} "
        f"(device={engine.device}, compute_type={engine.compute_type})..."
    )
    result = engine.transcribe(
        args.audio, min_speakers=args.min_speakers, max_speakers=args.max_speakers
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / Path(args.audio).stem
    srt_path, json_path = outputs.write_outputs(result, base)

    print(f"Done. language={result['language']}  duration={result['duration']}s")
    print(f"  SRT:  {srt_path}")
    print(f"  JSON: {json_path}")
    return 0
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
cd c:/tools/whisperx_project
uv run pytest tests/test_cli.py -v
```

Expected: PASS — 6 passed.

- [ ] **Step 5: Run the whole suite**

```bash
cd c:/tools/whisperx_project
uv run pytest -v
```

Expected: PASS — all tests green.

- [ ] **Step 6: Commit**

```bash
cd c:/tools/whisperx_project
git add src/whisperx_project/cli.py tests/test_cli.py
git commit -m "feat(cli): argparse flags + interactive model/language prompts"
```

---

## Task 7: Streamlit test harness

Not unit-tested (widget app). Verified manually in Task 8.

**Files:**
- Create: `src/whisperx_project/ui.py`

- [ ] **Step 1: Write the Streamlit app**

Create `c:\tools\whisperx_project\src\whisperx_project\ui.py`:

```python
"""Thin Streamlit test harness over TranscriptionEngine. Run:
    uv sync --extra ui
    uv run streamlit run src/whisperx_project/ui.py
"""
from __future__ import annotations

import streamlit as st

from . import models, outputs
from .engine import TranscriptionEngine


def get_engine(settings: dict) -> TranscriptionEngine:
    cache_key = (
        settings["model"],
        settings["device"],
        settings["compute_type"],
        settings["diarize"],
        settings["align"],
        settings["language"],
    )
    engine = st.session_state.get("_engine")
    if engine is None or st.session_state.get("_engine_key") != cache_key:
        engine = TranscriptionEngine(
            model=settings["model"],
            device=settings["device"] or None,
            compute_type=settings["compute_type"] or None,
            language=settings["language"] or None,
            diarize=settings["diarize"],
            align=settings["align"],
        )
        st.session_state["_engine"] = engine
        st.session_state["_engine_key"] = cache_key
    return engine


def main():
    st.set_page_config(page_title="WhisperX", layout="centered")
    st.title("WhisperX Transcriber")

    with st.sidebar:
        st.header("Settings")
        model_keys = list(models.MODEL_REGISTRY)
        default_idx = model_keys.index(models.DEFAULT_MODEL)
        model = st.selectbox(
            "Model",
            model_keys,
            index=default_idx,
            format_func=lambda k: f"{models.get_model(k).display}"
            + ("" if models.is_downloaded(k) else "  (needs download)"),
        )
        auto = st.checkbox("Auto-detect language", value=True)
        language = None
        if not auto:
            language = st.text_input("Language code (e.g. en, fr, de)", value="en")
        device = st.selectbox("Device", ["cuda", "cpu"], index=0)
        compute_type = st.selectbox(
            "Compute type", ["float16", "int8", "float32"], index=0
        )
        diarize = st.checkbox("Speaker diarization", value=True)
        align = st.checkbox("Word alignment", value=True)
        min_speakers = max_speakers = None
        if diarize:
            col1, col2 = st.columns(2)
            with col1:
                min_speakers = st.number_input("Min speakers", 0, 20, 0)
            with col2:
                max_speakers = st.number_input("Max speakers", 0, 20, 0)

    uploaded = st.file_uploader("Audio/video file", type=["wav", "mp3", "m4a", "flac", "mp4", "mkv"])

    if uploaded is not None and st.button("Transcribe", type="primary"):
        import tempfile

        suffix = "." + uploaded.name.rsplit(".", 1)[-1]
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        settings = {
            "model": model,
            "device": device,
            "compute_type": compute_type,
            "diarize": diarize,
            "align": align,
            "language": language,
        }
        try:
            with st.spinner("Loading model + transcribing (first run downloads the model)..."):
                engine = get_engine(settings)
                result = engine.transcribe(
                    tmp_path,
                    min_speakers=min_speakers or None,
                    max_speakers=max_speakers or None,
                )
        except Exception as exc:
            st.error(f"Transcription failed: {exc}")
            return

        st.success(
            f"Done — language: {result['language']}, duration: {result['duration']}s, "
            f"{len(result['segments'])} segments"
        )
        import json

        tab_srt, tab_json = st.tabs(["SRT", "JSON"])
        srt_text = outputs.to_srt(result)
        json_text = outputs.to_json(result)
        with tab_srt:
            st.code(srt_text, language="text")
            st.download_button("Download SRT", srt_text, file_name="transcript.srt", mime="text/plain")
        with tab_json:
            st.json(json.loads(json_text))
            st.download_button("Download JSON", json_text, file_name="transcript.json", mime="application/json")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Install the UI extra**

```bash
cd c:/tools/whisperx_project
uv sync --extra ui
```

Expected: streamlit installed; `uv.lock` updated.

- [ ] **Step 3: Smoke-import the module (catches syntax errors without launching the server)**

```bash
cd c:/tools/whisperx_project
uv run python -c "import whisperx_project.ui as ui; print('ui import ok')"
```

Expected: `ui import ok`.

- [ ] **Step 4: Commit**

```bash
cd c:/tools/whisperx_project
git add src/whisperx_project/ui.py uv.lock
git commit -m "feat(ui): Streamlit test harness over TranscriptionEngine"
```

---

## Task 8: End-to-end smoke test + README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Generate a short test audio clip with ffmpeg**

```bash
cd c:/tools/whisperx_project
ffmpeg -y -f lavfi -i "sine=frequency=440:duration=3" -ac 1 tests/smoke.wav
```

Expected: `tests/smoke.wav` created (3s tone). A pure tone has no speech, so transcription may be empty — this step only proves the pipeline runs end-to-end without crashing. For meaningful output, point it at real speech audio.

- [ ] **Step 2: Run the pipeline with the tiny model on CPU (fast, small download ~75 MB)**

```bash
cd c:/tools/whisperx_project
uv run python -c "from whisperx_project.engine import TranscriptionEngine; from whisperx_project import outputs; e=TranscriptionEngine('tiny', device='cpu', compute_type='int8', diarize=False, align=False); r=e.transcribe('tests/smoke.wav'); print('language', r['language']); print('segments', len(r['segments'])); s,j=outputs.write_outputs(r, 'transcripts/smoke'); print('wrote', s, j)"
```

Expected: prints `language <code>`, `segments N`, and `wrote transcripts\smoke.srt transcripts\smoke.json`. The two files exist. This confirms ASR + normalization + output writing work.

- [ ] **Step 3: Run with alignment + diarization on GPU (the real path — downloads large-v3 ~3 GB + alignment + pyannote model)**

> Requires the HF token in `.env` AND that you have accepted the license for the `pyannote/speaker-diarization-community-1` model on HuggingFace. If diarization 401s, open the model page on huggingface.co, accept the agreement, then retry.

```bash
cd c:/tools/whisperx_project
uv run whisperx-transcribe tests/smoke.wav --model large-v3 --device cuda --compute-type float16
```

Expected: downloads models into `models/asr` and `models/hf`, prints `Done. language=...`, and writes `transcripts\smoke.srt` + `transcripts\smoke.json`. Confirm `models/asr` now contains a `models--Systran--faster-whisper-large-v3` directory.

- [ ] **Step 4: Confirm JSON contains per-word and per-segment confidence**

```bash
cd c:/tools/whisperx_project
uv run python -c "import json; r=json.load(open('transcripts/smoke.json', encoding='utf-8')); print('diarized', r['diarized']); print('keys', list(r['segments'][0]) if r['segments'] else 'no segments')"
```

Expected: `diarized True` and segment keys include `confidence` and `words`. (If the tone produced no segments, re-run Step 3 on real speech audio to see populated word scores.)

- [ ] **Step 5: Test the interactive fallback path**

```bash
cd c:/tools/whisperx_project
uv run whisperx-transcribe tests/smoke.wav --device cpu --compute-type int8 --no-diarize --no-align
```

Expected: a numbered model menu prints (showing which models are downloaded), then it waits for input. Press Enter to pick the default, or type a number. Then it transcribes with `tiny` (or your pick) and writes outputs.

- [ ] **Step 6: (Optional) Launch the Streamlit UI**

```bash
cd c:/tools/whisperx_project
uv run streamlit run src/whisperx_project/ui.py
```

Expected: browser opens; upload `tests/smoke.wav`, pick a model, click Transcribe, see SRT + JSON tabs with download buttons.

- [ ] **Step 7: Write the README**

Replace the entire contents of `c:\tools\whisperx_project\README.md` with:

````markdown
# whisperx-project

Clean WhisperX backend (`whisperx_project`) with a CLI and a Streamlit test UI. Transcribes audio to SRT + JSON with word-level timestamps, per-word/per-segment confidence, and optional speaker diarization. All models cache under `models/`.

## Setup

Requires Python 3.12, uv, ffmpeg, and an NVIDIA GPU with a CUDA 12.8-capable driver.

```bash
uv sync --extra dev        # backend + tests
uv sync --extra ui         # add Streamlit (optional)
```

Put your HuggingFace read token in `.env`:

```
hf_token_read_only=hf_xxx
```

For diarization, also accept the license for `pyannote/speaker-diarization-community-1` on HuggingFace.

## CLI

```bash
# flags
uv run whisperx-transcribe audio.wav --model large-v3 --language en

# interactive (omit model/language to get prompts)
uv run whisperx-transcribe audio.wav

# CPU, no diarization
uv run whisperx-transcribe audio.wav --device cpu --compute-type int8 --no-diarize
```

Outputs `transcripts/<stem>.srt` and `transcripts/<stem>.json`.

## Streamlit UI

```bash
uv run streamlit run src/whisperx_project/ui.py
```

## Python API

```python
from whisperx_project.engine import TranscriptionEngine
from whisperx_project import outputs

engine = TranscriptionEngine(model="large-v3")          # diarize on by default
result = engine.transcribe("audio.wav")                 # -> dict
outputs.write_outputs(result, "transcripts/audio")
```

## Tests

```bash
uv run pytest
```

## Layout

- `src/whisperx_project/engine.py` — `TranscriptionEngine` (the only whisperx importer)
- `src/whisperx_project/outputs.py` — pure SRT/JSON formatters
- `src/whisperx_project/models.py` — model registry
- `src/whisperx_project/cli.py` — CLI
- `src/whisperx_project/ui.py` — Streamlit harness
- `models/` — model cache (asr + hf), gitignored
- `transcripts/` — outputs, gitignored
````

- [ ] **Step 8: Final full-suite run**

```bash
cd c:/tools/whisperx_project
uv run pytest -v
```

Expected: all unit tests pass (config, outputs, models, cli).

- [ ] **Step 9: Commit**

```bash
cd c:/tools/whisperx_project
git add README.md
git commit -m "docs: README with setup, CLI, API, UI, and test instructions"
```

---

## Self-Review (completed during planning)

**Spec coverage:**
- Models in `models/` — Task 1 (pyproject/config paths), Task 2 (MODELS_ASR/HF), Task 5 (download_root + HF_HOME). ✓
- HF token from `.env` — Task 2 (`load_hf_token`), Task 5 (used for diarization). ✓
- uv / .venv / Python 3.12 — Task 1. ✓
- SRT + JSON outputs — Task 3 (`outputs.py`), wired in Task 6 (CLI) and Task 7 (UI). ✓
- JSON confidence per-word + per-segment — Task 3 (`segment_confidence`), Task 5 (`_normalize`). ✓
- Auto-detect or forced language — Task 5 (`language=None` = auto), Task 6 (`--language`/prompt). ✓
- Select or download all models — Task 4 (registry of all 8), Task 6 (interactive menu + `is_downloaded` status), downloads are idempotent via `load_model(download_root=...)`. ✓
- Decoupled backend + thin CLI/UI — Task 5 engine is the sole whisperx importer; CLI/UI import only `engine`/`outputs`/`models`. ✓
- Diarization — Task 5. ✓
- Streamlit optional extra — Task 1 (`[project.optional-dependencies] ui`), Task 7. ✓

**Placeholder scan:** none. All code blocks are complete; all commands have expected output.

**Type/signature consistency:** `TranscriptionEngine.__init__` params match usage in `cli.main` and `ui.get_engine`. `outputs.write_outputs` returns `(srt_path, json_path)` used identically in CLI and smoke test. `models.DEFAULT_MODEL`, `MODEL_REGISTRY`, `get_model`, `is_downloaded`, `list_models`, `ModelInfo` referenced consistently across models/cli/ui. `prompt_model`/`prompt_language` use lazy `input` resolution so monkeypatching works.
