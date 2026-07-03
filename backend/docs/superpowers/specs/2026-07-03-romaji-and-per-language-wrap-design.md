# Romaji Subtitles + Per-Language Wrap

- **Date:** 2026-07-03
- **Status:** Approved (design); pending implementation plan
- **Depends on:** word-aligned `TranscriptionEngine` ([engine.py](../../../src/whisperx_project/engine.py)), existing re-segmentation in [outputs.py](../../../src/whisperx_project/outputs.py)
- **Upstream context:** [m-bain/whisperX#34 — Convert option for non-native speakers, e.g. Japanese to romaji](https://github.com/m-bain/whisperX/issues/34)

## Problem

A non-Japanese speaker cannot read kanji/kana subtitles, so they cannot sing along or
follow the audio. The readable form is **romaji** (Latin alphabet). Today the project
emits only Japanese-character SRT/JSON; there is no romaji output.

A second, related problem: the re-segmentation logic in [outputs.py](../../../src/whisperx_project/outputs.py)
is **Latin-centric** — `_CONJUNCTIONS = {and, or, but, …}` and `_is_sentence_end` looks
for `.!?`, not `。` ([outputs.py:29-48](../../../src/whisperx_project/outputs.py#L29-L48),
[outputs.py:147-149](../../../src/whisperx_project/outputs.py#L147-L149)). For Japanese
the "smart" break-point selection is inert, so the user wants to **skip the wrap** for
Japanese and keep one cue per WhisperX segment.

## Goal

1. **Romaji output for Japanese** — produce a separate `<base>.romaji.srt` whose cues are
   properly re-segmented Latin text with accurate timing, alongside the existing
   Japanese-character `<base>.srt`.
2. **Per-language wrap** — auto-skip the Latin-style re-segmentation for spaceless
   languages (`ja`, `zh`), so their primary subtitle is one cue per segment; make
   re-segmentation a clear, overridable choice everywhere (CLI already has it; the UI
   does not).

## Background / research

- **WhisperX already uses `jonatasgrosman/wav2vec2-large-xlsr-53-japanese`** as its default
  Japanese *alignment* model (the wav2vec2 CTC model that produces word timestamps — not the
  transcriber). Confirmed in the installed package
  ([`DEFAULT_ALIGN_MODELS_HF["ja"]`](../../../.venv/Lib/site-packages/whisperx/alignment.py)).
  We reuse its output; this design does not touch alignment.
- **Japanese "words" are single characters.** For `LANGUAGES_WITHOUT_SPACES = ["ja","zh"]`,
  WhisperX increments `word_idx` per character, so each emitted "word" is **one character
  with its own `start`/`end`** (karaoke-grade timing). This is the keystone fact for the
  romanization design (see Algorithm).
- **cutlet** ([polm/cutlet](https://github.com/polm/cutlet)) is the standard library used
  by the upstream issue's respondents. It is MeCab/fugashi under the hood, so it resolves
  **kanji → furigana → romaji** with morphological context — not a dumb character map. This
  matters because a lone kanji is ambiguous (`日` → nichi / hi / ka / bi …); only
  sentence-level analysis picks the right reading.
- **eadmaster's working script** (issue #34) romanizes finished ASS lines in place via
  `katsu.tagger` + `katsu.romaji_tokens`, with `use_foreign_spelling=True` (loanwords →
  English). We adopt the same cutlet setup. His script converts *finished* subtitle lines
  (no hard wrap, no timing redistribution); we cannot copy that directly because our SRT
  hard-wraps at 42 chars and we want timing on the romaji words.
- **Romaji is ~2–2.5× longer than Japanese** in character count ("こんにちは"→`konnichiwa`,
  "日本語"→`nihongo`). Therefore romaji cues must be re-segmented on the **Latin** text —
  converting finished Japanese cues would overflow the 42-char budget. This is the same
  point eadmaster makes in the issue: *"this has to be done before the lines are
  word-splitted."*
- **Dependency feasibility (Windows + Python 3.12):** `fugashi` ships Win64 wheels and
  supports Python 3.8+; `cutlet` is pure-Python on top of it; the `unidic` dictionary is a
  one-time ~500 MB download (`python -m unidic download`). All install cleanly in our
  `.venv` (verified via PyPI; cutlet/unidic are unrelated to torch, so the `uv sync` /
  CUDA-torch swap risk does not apply).

## Non-goals (YAGNI — explicitly deferred)

- **Chinese pinyin, Korean RR, other romanization systems.** Japanese→romaji only.
  `zh` still benefits from the auto-skip-wrap behavior, but gets no transliteration.
- **Furigana / hiragana output.** Romaji only.
- **Bilingual / inline romaji** (Japanese + romaji in one cue). Decided against — romaji
  is a separate file, keeping the Japanese subtitle untouched and avoiding 2-line-wrap
  conflicts.
- **Automatic CJK `max_chars_per_line` tuning.** Users can still override; we do not
  auto-shrink the budget per language.
- **Romaji for VTT/TXT/JSON.** v1 emits romaji SRT only (the readable subtitle form). Other
  formats can mirror later.

## Architecture

Two independent-but-related changes, both concentrated in the outputs layer.

### New module: `romaji.py`

A self-contained cutlet wrapper. **No `whisperx` import**, fully unit-testable, matches the
purity boundary of `outputs.py`.

Public surface:

- `SPACELESS_LANGUAGES = frozenset({"ja", "zh"})` — the languages for which the Latin
  re-segmentation logic does not apply (mirrors WhisperX's `LANGUAGES_WITHOUT_SPACES`).
  Defined here (not imported from whisperx) to keep `outputs.py`/`romaji.py` dependency-free.
- `ROMAJI_LANGUAGES = frozenset({"ja"})` — languages we can romanize.
- `is_cutlet_available() -> bool` — cheap import probe for graceful fallback.
- `romanize_result(result: dict) -> dict` — returns a **parallel** result dict of the same
  shape (`segments` → `text`/`words`/`start`/`end`/`speaker`) with Japanese replaced by
  romaji and `language` set to `"romaji"`. Timing is preserved per word (see Algorithm).
  Raises `RomajiUnavailable` if cutlet is missing.

Cutlet is constructed lazily (module-level singleton, created on first `romanize_result`
call) with `Cutlet()` defaults: **Modified Hepburn**, `use_foreign_spelling=True`.

### `outputs.py` changes

- `to_srt(result, *, resegment: bool | None = True, **limits)` — `resegment=None` now means
  **auto**: `result.get("language") not in SPACELESS_LANGUAGES` (so `ja`/`zh` → raw
  one-cue-per-segment, everything else → re-segmented). Explicit `True`/`False` still
  overrides. Centralizing auto here lets both CLI and UI pass `None` without having to know
  the language up front (auto-detect happens inside the engine).
- `to_vtt(...)` gains the same `resegment=None` auto semantics for consistency.
- `write_outputs(result, base_path, *, romaji: bool | None = None, **srt_kwargs)` — when
  `romaji` resolves true (`True`, or `None` and `result["language"] in ROMAJI_LANGUAGES`),
  build `romaji_result = romanize_result(result)` and write `<base>.romaji.srt` via
  `to_srt(romaji_result, resegment=True, **limits)` (romaji is Latin → always wrap). If
  cutlet is unavailable or romanization fails, warn and skip — the main `.srt`/`.json` are
  unaffected.

### `cli.py` changes

- Add `--resegment` (store_true, force on) alongside the existing `--raw-segments`
  (store_true, force off). **Neither = auto.** Precedence: `--raw-segments` > `--resegment`
  > auto. Resolved to `None`/`True`/`False` and passed to `write_outputs`.
- Add `--romaji` / `--no-romaji` (mutually exclusive store_true). Default = auto (on for
  `ja`). Resolved to `None`/`True`/`False` and passed to `write_outputs`.
- Print the romaji path alongside SRT/JSON when produced.

### `ui.py` changes

- Replace the re-segment checkbox with a **selectbox** `Re-segmentation: Auto / On / Off`
  (default Auto) → maps to `None`/`True`/`False`.
- Add `max_chars` and `max_lines` number inputs (parity with CLI; today the UI exposes only
  the on/off checkbox).
- Add a `Romaji (Japanese)` checkbox (default on). On transcribe, if romaji is requested and
  `result["language"] == "ja"` and cutlet is available, render a **"Romaji SRT" tab** with
  the romaji text and a download button.

### `pyproject.toml`

- New optional extra: `romaji = ["cutlet", "fugashi", "unidic"]`. Document the one-time
  `python -m unidic download`.

## Algorithm — `romanize_result` (the keystone)

Input: `result` whose `segments[i]` carry `text` (Japanese) and `words` (each a **single
character** with `start`/`end`, optional `score`/`speaker`). Output: a parallel result with
romaji.

For each segment:

### Step 1 — build the timed character stream

```python
timed_chars = [(w["word"], w.get("start"), w.get("end"), w.get("speaker"))
               for w in seg["words"] if w.get("word")]
```

Each entry is one character of `seg["text"]` (whitespace already excluded by WhisperX) with
its timing.

### Step 2 — morpheme-tokenize the segment text (context-aware)

```python
katsu = _cutlet()                       # lazy singleton
tokens = katsu.tagger(seg["text"])      # MeCab morphemes; surfaces concat back to the text
romaji_tokens = katsu.romaji_tokens(tokens)
```

Tagging the **original** `seg["text"]` (not `cutlet.normalize_text`) keeps morpheme surfaces
aligned to `timed_chars` by character count. MeCab still resolves kanji readings using the
full segment as context.

### Step 3 — map each morpheme onto character timestamps

Walk `timed_chars` with a pointer `i`, consuming the non-whitespace characters of each
morpheme `surface` in order. For morpheme `m` with romaji `r`:

- Consume `len(surface)` chars from `timed_chars` (skipping any whitespace in `surface`).
- Emit a romaji word `{word: r, start: first_consumed.start, end: last_consumed.end,
  speaker: first non-None speaker among consumed}`.
- Drop morphemes whose romaji is empty (punctuation/whitespace-only), but still advance the
  pointer past their `surface` so the stream stays aligned.

The segment's romaji `text` = `" ".join(romaji_words)`. Carry `seg["start"]`/`["end"]` and
`speaker` onto the segment.

### Step 4 — graceful fallback per segment

If the walk **desyncs** (surface characters do not match the `timed_chars` stream — e.g.
unexpected normalization drift) **or** `words` is empty (`--no-align`, or alignment failed),
fall back for that segment to **proportional timing**:

- Romanize the whole segment text (`katsu.romaji(seg["text"])`), split into romaji words.
- Spread `[seg.start, seg.end]` across the words by character weight.

This guarantees romaji is always produced when cutlet is present, even without word
alignment.

### Why this gives correct subtitles

The mapped romaji words are ordinary space-delimited tokens with `start`/`end`, so the
existing `resegment()` / `_wrap_words()` / `_cur_chars()` apply unchanged — the 42-char
budget is measured against the Latin text actually displayed, and cue boundaries use the
accurate (character-grade) timing inherited from alignment.

## Defaults

| Option | Default | Notes |
|---|---|---|
| romaji | **auto** (on for `ja`) | `--no-romaji` / UI checkbox to skip |
| resegment (primary) | **auto** (off for `ja`/`zh`, on otherwise) | `--resegment` / `--raw-segments` override |
| resegment (romaji file) | **on** | romaji is Latin; wrap always applies |
| romaji system | **Modified Hepburn** | cutlet default; most readable for non-natives |
| foreign spelling | **on** | `コンピュータ` → `computer`, not `konpyūta` |
| max_chars_per_line | 42 | unchanged |
| max_lines | 2 | unchanged |

## Public API

```python
# romaji.py
SPACELESS_LANGUAGES: frozenset[str]   # {"ja", "zh"}
ROMAJI_LANGUAGES: frozenset[str]      # {"ja"}
def is_cutlet_available() -> bool
def romanize_result(result: dict) -> dict   # raises RomajiUnavailable if cutlet missing

# outputs.py (changed signatures)
def to_srt(result, *, resegment: bool | None = True,
           max_chars_per_line=42, max_lines=2, max_duration=7.0,
           min_duration=1.0, gap_threshold=0.75) -> str
def to_vtt(result, *, resegment: bool | None = True, ...) -> str
def write_outputs(result, base_path, *, romaji: bool | None = None,
                  resegment: bool | None = True, ...) -> tuple[Path, Path]
```

**CLI** — add `--resegment`, `--romaji`, `--no-romaji` (keep `--raw-segments`).
**UI** — re-segment selectbox, `max_chars`/`max_lines` inputs, romaji checkbox + tab.

## Backward compatibility

- `to_srt`'s default changes `True` → `None` (auto). For non-`ja`/`zh` languages this is
  equivalent to the old `True`, so existing English-text tests and the smoke test are
  unaffected. New tests pin the `ja` auto-raw path explicitly.
- `--raw-segments` continues to force re-segmentation off (unchanged).
- `write_outputs` returns `(srt_path, json_path)` as before; the extra `.romaji.srt` is a
  side-effect write, not part of the return tuple (callers that assert on returned paths are
  unaffected).
- Existing `test_to_srt_*` / `test_write_outputs_*` tests use English fixtures → still pass.

## Tests (TDD)

`tests/test_romaji.py` (all `pytest.importorskip("cutlet")`):

1. `romanize_result` on a synthetic `ja` result with per-char `words` → romaji words whose
   `start`/`end` equal the consumed characters' min-start / max-end.
2. A morpheme spanning two characters gets `start` of the first, `end` of the second.
3. Kanji-reading sanity: a `"今日は"` segment romanizes to a string containing `kyō` and
   `wa` (assert substring, not exact tokenization).
4. Desync fallback: feed a segment whose `words` char stream disagrees with `text` →
   romaji still produced with timing inside `[seg.start, seg.end]` (proportional).
5. No-words fallback (`words=[]`, `--no-align` path) → segment-level proportional timing.
6. Foreign spelling: a katakana loanword segment yields the English word.
7. `is_cutlet_available()` reflects importability; `romanize_result` raises
   `RomajiUnavailable` when cutlet is monkeypatched unavailable.

`tests/test_outputs.py` additions:

1. `to_srt(result_ja, resegment=None)` (auto) equals `to_srt(result_ja, resegment=False)`.
2. `to_srt(result_en, resegment=None)` (auto) equals `to_srt(result_en, resegment=True)`.
3. `to_vtt` mirrors the auto semantics.

`tests/test_cli.py` additions:

1. `--resegment` forces on for a `ja` result (primary file is re-segmented despite auto).
2. `--raw-segments` overrides `--resegment` (precedence).
3. `--no-romaji` suppresses the `.romaji.srt`; default (auto) writes it for `ja`.
4. `write_outputs` writes `<base>.romaji.srt` only when `romaji` resolved true and
   `language == "ja"`; no romaji file for `en`.

## Open questions / future enhancements

- **Proportional-timing quality.** If the char-mapped timing proves fragile on real audio,
  the per-segment fallback (#3) may become the default; revisit after smoke-testing on a
  real Japanese clip.
- **Chinese pinyin / Korean RR** via the same `romanize_result` shape (extend
  `ROMAJI_LANGUAGES` + a per-language converter).
- **Furigana / bilingual output** as additional file variants.
- **Romaji VTT/TXT** mirroring the SRT path.

## References

- [m-bain/whisperX issue #34 — Convert option for non-native speakers (Japanese → romaji)](https://github.com/m-bain/whisperX/issues/34)
- [polm/cutlet — Japanese → romaji via MeCab](https://github.com/polm/cutlet)
- [polm/fugashi — Cython MeCab wrapper (Win64 wheels)](https://github.com/polm/fugashi)
- [jonatasgrosman/wav2vec2-large-xlsr-53-japanese — WhisperX's ja alignment model](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-japanese)
- Prior spec: [SRT Re-segmentation (Quality Subtitles)](./2026-06-14-srt-resegmentation-design.md)
