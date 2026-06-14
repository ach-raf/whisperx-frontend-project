# SRT Re-segmentation (Quality Subtitles)

- **Date:** 2026-06-14
- **Status:** Approved (design); pending implementation plan
- **Depends on:** existing `TranscriptionEngine` with word alignment ([engine.py](../../../src/whisperx_project/engine.py))

## Problem

WhisperX emits one "segment" per SRT cue, and `outputs.to_srt` writes each segment's
text on a single line ([outputs.py:27-37](../../../src/whisperx_project/outputs.py#L27-L37)).
With `batch_size=16`, segments on real audio routinely run 150–300 characters and 15–30
seconds. The result is "huge long lines" that are hard to read and render poorly.

This is a well-known, widely-discussed problem across both Whisper and WhisperX
([openai/whisper#314](https://github.com/openai/whisper/discussions/314),
[m-bain/whisperX#829](https://github.com/m-bain/whisperX/issues/829)). WhisperX does
**not** re-cut segments; there is no setting that fixes it.

## Goal

Cut long WhisperX segments into well-formed subtitle cues using the per-word timestamps
that alignment already produces, **on by default**, with a raw (one-cue-per-segment)
escape hatch.

## Background / research

- **Word timestamps are the enabler.** With per-word timing, every potential break point
  already has accurate start/end times, so splitting anywhere is trivial
  ([glangford, openai/whisper#314](https://github.com/openai/whisper/discussions/314)).
  WhisperX alignment gives us `word/start/end/score/speaker` per word, captured in
  [engine.py:132-141](../../../src/whisperx_project/engine.py#L132-L141).
- **The #1 readability complaint is bad break points**, not length: dangling 1–2 words on
  the next line, full-stops mid-sentence, people's names split across cues
  ([dev-vinc](https://github.com/openai/whisper/discussions/314),
  [Francoyy](https://github.com/openai/whisper/discussions/314)). Good break-point
  selection is what separates a quality SRT from a mediocre one.
- **glangford's `SubtitleBlock`** ([openai/whisper#314](https://github.com/openai/whisper/discussions/314))
  is the clean reference: accumulate words into a timed block; when the next word would
  exceed `max_line_length` (and isn't a hyphenated continuation), start a new line; when
  the block is full, yield it. This maps directly onto our pure-function `outputs.py`.
- **spaCy-based grammatical breaks** ([subwisp](https://github.com/m-bain/whisperX/issues/829))
  give the best break quality but are a heavy, English-centric dependency; glangford calls
  them "overkill for most content," and NLP grammars do not generalize across languages
  ([ryanheise](https://github.com/openai/whisper/discussions/314)).
- **Broadcast numbers:** ~42 chars/line (Netflix/Amara), max 2 lines/cue, max ~7s
  duration; BBC 160–180 WPM. glangford's key clarification: the BBC's stricter 37-char
  figure is **broadcast-only** — for online video the recommendation is screen-width %, so
  42 is the right default.

## Non-goals (YAGNI — explicitly deferred)

- **spaCy / NLP grammatical breaks.** Heuristic punctuation + balance gets the majority of
  the win at zero dependency cost and works across languages. spaCy is reserved as a
  future enhancement if heuristic breaks prove insufficient on real audio.
- **Reading-speed (CPS) limit.** With speech-true timing, a cue's on-screen time *is* the
  speech time, so CPS is mostly informational — it constrains the speech, not our packing.
  Leaving it out avoids over-engineering. Can be added later as a documented guard.
- **VTT output, display-time extension policies, minimum inter-cue gap.** Out of scope for v1.
- **Named-entity preservation.** A simple don't-split-hyphenated-words rule covers the
  common case cheaply; full NER needs NLP.

## Architecture

All logic stays in [outputs.py](../../../src/whisperx_project/outputs.py): pure functions,
no `whisperx` import, fully unit-testable — matching the existing boundary where outputs
know nothing about the engine.

New / changed functions:

- **`resegment(result, *, max_chars_per_line, max_lines, max_duration, min_duration, gap_threshold) -> list[dict]`**
  — the new core. Returns a list of cues, each `{"start": float, "end": float, "lines": [str, ...], "speaker": str|None}`.
- **`to_srt(result, *, resegment=True, **limits) -> str`** — when `resegment=True`
  (new default), build cues via `resegment` and render; when `False`, the existing
  one-cue-per-segment behavior (the escape hatch).
- `format_ts`, `segment_confidence`, `to_json` unchanged.
- `write_outputs(result, base_path, **srt_kwargs)` forwards the SRT kwargs to `to_srt`.

The Streamlit UI ([ui.py:108](../../../src/whisperx_project/ui.py#L108)) already calls
`outputs.to_srt(result)`, so it benefits from the new default automatically; only a sidebar
toggle is added.

## Algorithm

Input: the `result` dict, whose `segments` each carry a `words` list (each word has
`word`, `start`, `end`, optional `score`, optional `speaker`).

### Step 1 — flatten the word stream

Walk `segments` in order, emitting a flat list of word tokens. Each token keeps its
`word` text, timing, and `speaker`. (Original segment boundaries are not directly needed;
breaks are driven by timing, punctuation, and speaker.)

### Step 2 — accumulate words into cues

Maintain a current cue (list of lines, each a list of words; start time; provisional end
time; speaker). For each token, decide:

**Forced close (close the current cue *before* this word, start a new cue):**
- **Speaker change** — the word's speaker differs from the current cue's speaker. Never
  merge two speakers into one cue.
- **Large inter-word gap** — `(word.start - prev_word.end) > gap_threshold`. A natural
  pause is a cue boundary (mirrors Whisper's `max_words_per_line` respecting segment ends).
- **Sentence-end overflow** — the previous word ended a sentence (`.`, `!`, `?`) **and**
  adding this word would overflow the cue (chars or line-count or duration). Sentence ends
  are *preferred* close points: break here rather than mid-sentence.

**Line wrap (the word would make the current line exceed `max_chars_per_line`):**
- If the cue still has room for another line (`len(lines) < max_lines`): wrap to a new
  line. When wrapping, back up to the best break point within the current cue rather than
  always breaking at the overflow — priority:
  1. sentence-end punctuation,
  2. clause punctuation (`,`, `;`, `:`, `—`, `–`),
  3. a conjunction (`and`, `or`, `but`, `because`, `so`, `which`, …),
  4. a balanced split (greedy fill that keeps the two lines reasonably even).
  This is the rule that eliminates dangling-word and split-name complaints.
  The `[SPEAKER_XX] ` prefix (when present) counts toward the **first** line's
  `max_chars_per_line` budget so diarized cues never overflow.
- If the cue is already at `max_lines`: close it (at the best break point ≤ current
  position) and start a new cue with the word.

**Duration guard:** if adding the word makes `word.end - cue.start > max_duration`, close
the cue first.

**Don't split hyphenated words:** a token starting with `-` (a hyphenated continuation)
stays on the current line even if it would overflow, matching glangford's rule.

### Step 3 — finish and guard

- Close the final cue at end of stream.
- **Orphan/widow avoidance:** when closing/wrapping, if the resulting last line would hold
  only 1–2 short words and rebalancing (moving one word between lines) is possible without
  breaking a forced boundary, rebalance.
- **Min-duration guard:** if a closed cue is shorter than `min_duration`, extend its `end`
  to `start + min_duration`, clamped to the next cue's `start`, so short sentences don't
  flicker.
- Cue timing: `start = first word.start`, `end = last word.end` (accurate word times).

### Step 4 — render

Each cue → `{index}\n{start} --> {end}\n{speaker? + lines joined by \n}`, cues joined by
`\n\n`, trailing newline. Speaker prefix (`[SPEAKER_XX] `) prepended to the first line
when present, matching today's format.

### Graceful degradation

If a segment has **no usable word timings** (alignment disabled or failed —
[engine.py:113-126](../../../src/whisperx_project/engine.py#L113-L126) sets `words=[]`),
it cannot be time-split: emit it verbatim as one cue using the segment's own `start`/`end`/
`text`/`speaker`. So `--no-align` degrades cleanly to today's behavior.

## Defaults

| Limit | Default | Source |
|---|---|---|
| `max_chars_per_line` | **42** | Netflix/Amara (BBC 37 is broadcast-only) |
| `max_lines` | **2** | Netflix/BBC ("avoid 3 or more") |
| `max_duration` | **7.0** s | Netflix max |
| `min_duration` | **1.0** s | anti-flicker |
| `gap_threshold` | **0.75** s | natural-pause heuristic |

CJK and other dense-script languages can pass a smaller `max_chars_per_line` (≈21) via the
CLI/UI override.

## Public API

**Function:**

```python
to_srt(
    result: dict,
    *,
    resegment: bool = True,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> str
```

**CLI** ([cli.py](../../../src/whisperx_project/cli.py)) — add:
- `--raw-segments` — opt out of re-segmentation (default = quality SRT).
- `--max-chars INT` (default 42), `--max-lines INT` (default 2), `--max-duration FLOAT`
  (default 7.0) — overrides forwarded to `to_srt`.

**UI** ([ui.py](../../../src/whisperx_project/ui.py)) — add a sidebar checkbox
"Re-segment subtitles (recommended)" (on by default), passed to `outputs.to_srt`.

## Backward compatibility

Default-ON changes `to_srt`'s output. The existing `test_to_srt_*` tests assert the old
one-cue-per-segment output; they will be rewritten to assert re-segmented output (short
segments pass through nearly unchanged) **and** a new `to_srt(..., resegment=False)` test
pins the raw behavior. The raw path is the documented escape hatch.

## Tests (TDD)

New cases in `tests/test_outputs.py`:

1. A long single segment (many words spanning > 7s / > 84 chars) splits into ≥ 2 cues;
   every cue ≤ `max_chars_per_line * max_lines` chars, ≤ `max_lines` lines, ≤
   `max_duration`.
2. A speaker change between words forces a cue boundary; no cue contains two speakers.
3. When two break points exist, the sentence-end one is chosen over a mid-sentence one.
4. A hyphenated continuation word is not split across lines.
5. Orphan rebalancing: no cue ends with a 1–2 word stub when rebalancing was possible.
6. Min-duration padding extends a sub-1s cue's end (clamped to the next cue).
7. A segment with empty `words` passes through verbatim (one cue).
8. `to_srt(..., resegment=False)` reproduces today's exact output (regression pin).
9. Indices are sequential from 1; cue timestamps are monotonic and non-overlapping.
10. End-to-end sanity on `tests/smoke.wav` (its single short segment → one cue, unchanged
    text).

## Open questions / future enhancements

- **CPS guard** as an optional, documented cap on chars packed per cue.
- **spaCy grammatical breaks** if heuristic break points prove insufficient on real audio.
- **VTT output**, display-time extension past speech end, minimum inter-cue gap.
- A `--subtitle-preset` (e.g. `broadcast` vs `online` vs `dense-cjk`) bundling limit sets.

## References

- [openai/whisper discussion #314 — Improve default line lengths](https://github.com/openai/whisper/discussions/314)
  (glangford's `SubtitleBlock` reference algorithm, the dangling-word complaint, BBC/Netflix numbers)
- [m-bain/whisperX issue #829 — Natural segmentation (subwisp/spaCy)](https://github.com/m-bain/whisperX/issues/829)
- [Netflix English Timed Text Style Guide](https://partnerhelp.netflixstudios.com/hc/en-us/articles/30806198616339-English-UK-Timed-Text-Style-Guide)
- [BBC Subtitle Guidelines](https://www.bbc.co.uk/accessibility/forproducts/guides/subtitles/)
