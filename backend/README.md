# whisperx-project

Clean WhisperX backend (`whisperx_project`) with a CLI and a Streamlit test UI. Transcribes audio to **SRT + JSON** with word-level timestamps, per-word/per-segment confidence, and optional speaker diarization. All models cache under `models/`.

Python 3.12 · NVIDIA GPU (CUDA 12.8) · ffmpeg required.

---

## Install (pip — easy)

Create a venv, activate it, then:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .          # installs the whisperx_project package + the `whisperx-transcribe` command
```

> CPU-only? Skip the first line and the rest still installs (use `--device cpu --compute-type int8`).

## Install (uv)

Requires uv ≥ 0.5 (the spec's `[[tool.uv.index]]` CUDA block needs it):

```bash
uv sync --extra ui       # backend + Streamlit + tests
```

## HF token

Put a read token in `.env`:

```
hf_token_read_only=hf_xxxxxxxxxxxxxxxxxxxx
```

For **speaker diarization**, also accept the license for `pyannote/speaker-diarization-community-1` on <https://huggingface.co> (the token alone is not enough).

## Romaji subtitles (Japanese)

For Japanese audio, the CLI/UI emits an extra `<base>.romaji.srt` (Latin alphabet)
alongside the Japanese `<base>.srt`, so non-Japanese readers can follow along. It is
auto-generated when the detected language is `ja`; pass `--no-romaji` to skip it, or
`--romaji` to force it on for other languages.

Romaji requires the optional `romaji` extra (cutlet + MeCab/fugashi):

```bash
pip install -e ".[romaji]"
python -m unidic download   # one-time ~500 MB dictionary download
```

If the extra is not installed, romaji is silently skipped (the main SRT/JSON are
unaffected).

## CLI

```bash
# full flags
whisperx-transcribe audio.wav --model large-v3 --language en

# interactive (omit model/language -> prompts with a model menu that downloads on first use)
whisperx-transcribe audio.wav

# CPU, no diarization
whisperx-transcribe audio.wav --device cpu --compute-type int8 --no-diarize
```

Flags: `--model {tiny|base|small|medium|large-v1|large-v2|large-v3|large-v3-turbo}`,
`--language en|auto`, `--device cuda|cpu`, `--compute-type float16|int8|float32`,
`--no-diarize`, `--no-align`, `--min-speakers N`, `--max-speakers N`, `--batch-size N`,
`--output-dir DIR`.

Outputs `transcripts/<stem>.srt` and `transcripts/<stem>.json`.

## Streamlit UI

```bash
streamlit run src/whisperx_project/ui.py
```

Upload a file, pick a model, click Transcribe, get SRT + JSON tabs with download buttons.

## Python API

```python
from whisperx_project.engine import TranscriptionEngine
from whisperx_project import outputs

engine = TranscriptionEngine(model="large-v3")   # diarize on by default
result = engine.transcribe("audio.wav")          # -> dict
outputs.write_outputs(result, "transcripts/audio")
```

Result dict: `{audio, language, model, diarized, duration, segments:[{id, start, end, text, speaker, confidence, words:[{word, start, end, score, speaker}]}]}`.

## Tests

```bash
pytest
```

## Layout

```
src/whisperx_project/
  engine.py    TranscriptionEngine (the only whisperx importer)
  outputs.py   pure SRT/JSON formatters
  models.py    model registry
  cli.py       CLI (flags + interactive)
  ui.py        Streamlit harness
models/        model cache (asr/ + hf/), gitignored
transcripts/   outputs, gitignored
```
