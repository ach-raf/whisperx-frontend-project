# WhisperX Transcriber — Design Spec

**Date:** 2026-06-14
**Status:** Approved (pending implementation plan)
**Working dir:** `c:\tools\whisperx_project`

## 1. Goal

A clean, decoupled Python backend that runs WhisperX transcription with word-level timestamps, per-word confidence, and speaker diarization. It writes SRT and JSON output, supports auto-detected or forced language, and lets the user select any Whisper model — downloading it on first use into a local `models/` folder. Two thin consumers (a CLI and a Streamlit test harness) sit on top of the backend; neither is coupled to its internals.

## 2. Requirements (confirmed with user)

- **Backend first.** A clean, importable package. CLI and UI are thin consumers that pass plain Python types in and get plain dicts out. The backend knows nothing about argparse or Streamlit.
- **Models in `models/`.** All model caches live under one `models/` root.
- **HF token from `.env`.** Existing variable `hf_token_read_only` is loaded automatically; used for diarization (and any gated alignment models).
- **uv project, Python 3.12, `.venv`.** Already scaffolded.
- **Outputs: SRT + JSON**, always both. JSON carries confidence.
- **Confidence granularity:** per-word **and** per-segment average.
- **Language:** auto-detect (default) or forced via a language code.
- **Model selection:** the full Whisper model roster, selectable; downloaded on first use.
- **Diarization:** included (speaker labels in SRT and JSON).
- **Interface:** CLI flags with interactive fallback when flags are omitted.
- **Test UI:** Streamlit, installed as an optional extra so the backend stays lean.
- **Hardware target:** NVIDIA RTX 3060 12 GB, Windows 10, ffmpeg present.

## 3. Naming fix

The `uv init` scaffold named the project `whisperx`, which collides with the `whisperx` **library** installed as a dependency. Rename:

- Distribution name (`[project] name`): `whisperx-project`
- Import package: `whisperx_project` (so `import whisperx` = library, `import whisperx_project` = our code — no shadowing)

## 4. Architecture decision

**Chosen: `TranscriptionEngine` class (Approach B).**

Alternatives considered:
- **A. Single `transcribe()` function** — reloads the model on every call. Painful for the UI, which transcribes many files.
- **B. `TranscriptionEngine`** — load/configure once, transcribe many. The UI caches the engine so a model stays warm across files. *(chosen)*
- **C. Expose each whisperx step separately** — maximum flexibility, but consumers re-wire the pipeline. More coupling, not less.

The engine takes plain types (paths, strings, bools) and returns plain dicts. It is the only place that imports `whisperx`.

## 5. Package layout

```
whisperx_project/
├── pyproject.toml          # name = "whisperx-project", package = whisperx_project
├── .env                    # hf_token_read_only=...  (existing)
├── .python-version         # 3.12 (existing)
├── models/                 # single cache root (existing, empty)
│   ├── asr/                #   whisper ASR models (CTranslate2, via download_root)
│   └── hf/                 #   alignment (wav2vec2) + diarization (pyannote) via HF_HOME
├── transcripts/            # SRT + JSON outputs (created at runtime)
├── src/whisperx_project/
│   ├── __init__.py
│   ├── config.py           # paths, load HF token from .env, device defaults
│   ├── models.py           # MODEL_REGISTRY + select/download logic
│   ├── engine.py           # TranscriptionEngine (the core)
│   ├── outputs.py          # to_srt(), to_json() — pure, testable
│   ├── cli.py              # CLI: flags + interactive fallback
│   └── ui.py               # Streamlit test harness (thin)
└── tests/
    ├── test_outputs.py     # SRT/JSON formatters against fixture data
    ├── test_models.py      # registry, selection, download-status checks
    └── fixtures/           # tiny synthetic transcript dicts, no real audio needed
```

## 6. Model registry (`models.py`)

A `MODEL_REGISTRY: dict[str, ModelInfo]` where `ModelInfo` has `key`, `display`, `vram_gb` (float16 estimate), and `description`.

| Key | Display | ~VRAM (float16) |
|---|---|---|
| `tiny` | Tiny | ~1 GB |
| `base` | Base | ~1 GB |
| `small` | Small | ~2 GB |
| `medium` | Medium | ~5 GB |
| `large-v1` | Large v1 | ~10 GB |
| `large-v2` | Large v2 | ~10 GB |
| `large-v3` | Large v3 (recommended default) | ~10 GB |
| `large-v3-turbo` | Large v3 Turbo | ~6 GB |

Functions:
- `list_models() -> list[ModelInfo]`
- `get_model(key) -> ModelInfo` (raises on unknown key)
- `is_downloaded(key) -> bool` — checks `models/asr/` for the expected directory
- `resolve_model(key) -> str` — returns the key, triggering download lazily via `whisperx.load_model(..., download_root=MODELS_ASR)` inside the engine

The "select or download if first time" behaviour falls out of `whisperx.load_model`'s own caching at `download_root`; the registry only adds listing, status, and a friendly menu.

## 7. Config (`config.py`)

- `PROJECT_ROOT`, `MODELS_DIR`, `MODELS_ASR`, `MODELS_HF`, `TRANSCRIPTS_DIR` (all derived, dirs created on import via `Path.mkdir(parents=True, exist_ok=True)`).
- `load_hf_token() -> str | None` — reads `.env` with python-dotenv, returns `hf_token_read_only`. Missing token with diarization enabled raises a clear error.
- `DEFAULT_DEVICE = "cuda"` (falls back to `"cpu"` if CUDA unavailable, detected via `torch.cuda.is_available()`).
- `DEFAULT_COMPUTE_TYPE = {"cuda": "float16", "cpu": "int8"}`.
- Sets `HF_HOME` env var to `MODELS_HF` so both alignment (wav2vec2) and diarization (pyannote) models cache under `models/hf`. (ASR models use `download_root=MODELS_ASR` separately, since CTranslate2 caches by its own path.)

## 8. Engine (`engine.py`)

```python
class TranscriptionEngine:
    def __init__(self, model: str = "large-v3",
                 device: str | None = None,        # default from config
                 compute_type: str | None = None,  # default from config
                 language: str | None = None,      # None = auto-detect
                 diarize: bool = True,
                 align: bool = True,
                 batch_size: int = 16,
                 hf_token: str | None = None):
        # loads the ASR model once (download on first use)

    def transcribe(self, audio_path: str | Path,
                   min_speakers: int | None = None,
                   max_speakers: int | None = None) -> dict:
        # 1. load_audio
        # 2. transcribe (batched) -> segments + detected language
        # 3. align (word timestamps + per-word confidence) if align=True
        # 4. diarize + assign_word_speakers if diarize=True
        # 5. return normalized dict (see §9)
```

Pipeline follows the README's Python usage. Alignment model is auto-selected by `whisperx.load_align_model(language_code=...)`; for a language with no default align model, alignment is skipped with a warning (transcription still returns, just segment-level). Diarization requires the HF token; missing token with `diarize=True` is a clear error before any work begins.

The detected/forced language is echoed in the result. If `language=None` and whisper auto-detects, that detected code is used for alignment.

## 9. Output schema (`outputs.py`)

Normalized result dict produced by the engine:

```jsonc
{
  "audio": "path/to/file.wav",
  "language": "en",                 // detected or forced
  "model": "large-v3",
  "diarized": true,
  "duration": 123.45,               // seconds, from last segment end (best-effort)
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 2.51,
      "text": "Hello world.",
      "speaker": "SPEAKER_00",      // null if not diarized
      "confidence": 0.94,           // mean of word scores; null if unaligned
      "words": [
        { "word": "Hello", "start": 0.0, "end": 0.5, "score": 0.97, "speaker": "SPEAKER_00" }
      ]
    }
  ]
}
```

Pure formatting functions (no I/O, no whisperx import — fully unit-testable):
- `to_srt(result) -> str` — standard SRT. Each cue: `INDEX\nHH:MM:SS,mmm --> HH:MM:SS,mmm\n[SPEAKER_00] text\n\n`. Speaker prefix omitted when not diarized. One cue per segment (whisperx segments are already sentence-ish via VAD/nltk).
- `to_json(result) -> str` — `json.dumps(..., indent=2, ensure_ascii=False)`.
- `write_outputs(result, base_path)` — writes `<base>.srt` and `<base>.json` next to each other (used by CLI/UI; the formatters themselves stay pure).

Timestamp format helper: `_format_ts(seconds) -> "HH:MM:SS,mmm"`.

## 10. CLI (`cli.py`)

Entry point registered in `pyproject.toml` under `[project.scripts]` as `whisperx-transcribe`. Also runnable as `python -m whisperx_project`.

```
whisperx-transcribe <audio> [options]
  --model {tiny|base|small|medium|large-v1|large-v2|large-v3|large-v3-turbo}
  --language LANG        ISO code (e.g. en) or "auto"; omit -> interactive
  --device {cuda|cpu}    default: cuda if available else cpu
  --compute-type T       default: float16 (cuda) / int8 (cpu)
  --no-diarize           turn off speaker diarization
  --no-align             turn off word alignment
  --min-speakers N
  --max-speakers N
  --batch-size N         default 16
  --output-dir DIR       default: transcripts/
```

Interactive fallback (when a flag is omitted):
- `--model` omitted → numbered menu from `MODEL_REGISTRY`, each line shows `✓ downloaded` / `· needs download (~VRAM)`. Selecting a not-yet-downloaded model triggers the download during engine init, with a printed notice.
- `--language` omitted → prompt: auto-detect (default) or enter a code.
- Device/compute use config defaults silently.

Always writes both SRT and JSON to `--output-dir`, named after the audio stem, and prints their paths.

## 11. Streamlit UI (`ui.py`)

Run with `streamlit run src/whisperx_project/ui.py`. Thin harness:
- Sidebar: model `selectbox` (from registry, with download-status emoji), language (checkbox "auto-detect" + disabled selectbox when off), device, compute_type, `diarize` checkbox, min/max speakers (shown only when diarize on), batch_size.
- Main: file uploader (audio/video), "Transcribe" button, progress text.
- Results: detected language + duration, two tabs — **SRT** (monospace text + download button) and **JSON** (collapsible tree + download button).
- Engine cached in `st.session_state` keyed by `(model, device, compute_type, diarize, align, language)` so the model is loaded once and reused across files. A change to those settings rebuilds the engine.

## 12. Dependencies & setup

`pyproject.toml`:
- `[project] name = "whisperx-project"`, `requires-python = ">=3.12"`.
- Core deps: `whisperx` (the library), `python-dotenv`.
- Optional extra: `[project.optional-dependencies] ui = ["streamlit"]`. Install backend only with `uv sync`; add the UI with `uv sync --extra ui`.
- `[project.scripts] whisperx-transcribe = "whisperx_project.cli:main"`.

**CUDA / torch setup (flagged risk):** whisperx depends on torch built for CUDA 12.8. On Windows, `uv add whisperx` may pull CPU torch by default. The `pyproject.toml` will declare the PyTorch CUDA-12.8 index via `[tool.uv]` `index`/`sources` so `uv sync` resolves GPU wheels. Verification step: after install, `python -c "import torch; print(torch.cuda.is_available())"` must print `True`. If CUDA wheels don't resolve cleanly, fall back to installing torch from the official index before `uv sync`.

whisperx also needs ffmpeg (present) and accepts the HF token for the `speaker-diarization-community-1` model — the user must accept that model's license agreement on HuggingFace once (diarization will otherwise fail with a clear 401/agreement error).

## 13. Testing

- `test_outputs.py`: feed fixture result dicts, assert exact SRT string (index, `HH:MM:SS,mmm` formatting, speaker prefix presence/absence, blank-line separators) and JSON shape (round-trip parse, confidence = mean of word scores, speaker null when not diarized). Edge cases: empty segments, words without scores, missing speaker.
- `test_models.py`: registry completeness (all 8 keys), `is_downloaded` truthiness logic without needing real downloads, `get_model` raises on unknown key.
- The engine itself is **not** unit-tested with real audio (GPU + model downloads are slow/flaky in CI). Instead, `outputs.py` is kept pure and fully covered, and the engine is exercised by a manual smoke test in the plan.
- Smoke test (manual, in the plan): transcribe a short clip with `tiny` on CPU as a fast end-to-end check, then one run with `large-v3` + diarize on GPU.

## 14. Out of scope (YAGNI)

- No ASS subtitle output (removed upstream; SRT only).
- No `.txt` / `.vtt` outputs (SRT + JSON only, as requested).
- No batch/multi-file queue in the UI.
- No real-time/microphone streaming.
- No persistence/database of past runs.
- No model quantization UI beyond `--compute-type`.
