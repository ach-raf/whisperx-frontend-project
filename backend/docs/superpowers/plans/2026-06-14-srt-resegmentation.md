# SRT Re-segmentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut WhisperX's long segments into well-formed subtitle cues (≤42 chars/line, ≤2 lines, ≤7s) using per-word timestamps, on by default, with a raw escape hatch.

**Architecture:** All logic lives in `src/whisperx_project/outputs.py` as pure functions (no `whisperx` import). A two-phase algorithm: (1) `_resegment` walks the per-word stream and decides cue boundaries (speaker change, large gap, sentence-end after a line, hard char/duration caps); (2) `_wrap_words` lays each cue's words into ≤ N lines within budget, preferring punctuation/conjunction breaks and avoiding orphan stubs. `to_srt` gains a `resegment=True` default and a shared renderer; CLI/UI get a `--raw-segments` opt-out plus limit overrides.

**Tech Stack:** Python 3.12, pytest. No new dependencies.

**Spec:** [docs/superpowers/specs/2026-06-14-srt-resegmentation-design.md](../specs/2026-06-14-srt-resegmentation-design.md)

---

## File Structure

- **Modify** `src/whisperx_project/outputs.py` — add line-wrap helpers, `_resegment`/`resegment`, `_raw_cues`; change `to_srt` and `write_outputs` signatures. (One file, one responsibility: formatting.)
- **Modify** `tests/test_outputs.py` — update the diarized fixture for word/text consistency; add re-segmentation, wrap, boundary, and regression tests.
- **Modify** `src/whisperx_project/cli.py` — add `--raw-segments`, `--max-chars`, `--max-lines`, `--max-duration`; forward to `write_outputs`.
- **Modify** `tests/test_cli.py` — assert the new flags parse.
- **Modify** `src/whisperx_project/ui.py` — add a sidebar checkbox; pass `resegment` to `to_srt`.

Tasks are ordered so each builds on a leaf function: wrapping (Task 1) → segmentation (Task 2) → rendering/`to_srt` + back-compat (Task 3) → `write_outputs` (Task 4) → CLI (Task 5) → UI (Task 6).

---

### Task 1: Line wrapping (`_wrap_words`)

**Files:**
- Modify: `src/whisperx_project/outputs.py` (add after `segment_confidence`)
- Test: `tests/test_outputs.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_outputs.py` (top of file, after the existing imports):

```python
from whisperx_project.outputs import _wrap_words


def _w(word, start=0.0, end=1.0, speaker=None):
    return {"word": word, "start": start, "end": end, "speaker": speaker}


def test_wrap_fits_one_line():
    words = [_w("Hello"), _w("world.")]
    assert _wrap_words(words, None, 42, 2) == ["Hello world."]


def test_wrap_one_line_with_speaker_prefix_in_budget():
    words = [_w("Hello"), _w("world.")]
    # "[SPEAKER_00] Hello world." is 26 chars, fits in 42
    assert _wrap_words(words, "SPEAKER_00", 42, 2) == ["[SPEAKER_00] Hello world."]


def test_wrap_two_lines_prefers_clause_break():
    # 14 words, ~78 chars -> needs 2 lines. Break should land after the comma
    # (a clause break) rather than mid-phrase.
    sentence = "I went to the store, and then I walked back home again today."
    words = [_w(tok) for tok in sentence.split()]
    lines = _wrap_words(words, None, 42, 2)
    assert len(lines) == 2
    assert all(len(ln) <= 42 for ln in lines)
    assert " ".join(lines) == sentence
    # the comma ends up at the end of line 1 (clause break preferred)
    assert lines[0].rstrip().endswith(",")


def test_wrap_avoids_orphan_last_line():
    # Sentence where a naive split would leave 1 word on line 2.
    sentence = "a b c d e f g h i j k l m n o p q r s t u v w x y z now"
    words = [_w(tok) for tok in sentence.split()]
    lines = _wrap_words(words, None, 42, 2)
    assert len(lines) == 2
    # last line must not be a 1-2 word orphan when a better split exists
    assert len(lines[1].split()) > 2


def test_wrap_overlong_word_stays_intact():
    # A single word longer than the budget is not split; it overflows on its own line.
    words = [_w("antidisestablishmentarianism" * 2)]
    lines = _wrap_words(words, None, 42, 2)
    assert lines == ["antidisestablishmentarianism" * 2]


def test_wrap_respects_max_lines():
    # Many short words: with max_lines=1 everything lands on one overflowing line.
    words = [_w(t) for t in "one two three four five six seven eight nine ten".split()]
    lines = _wrap_words(words, None, 42, 1)
    assert len(lines) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_outputs.py -v -k wrap`
Expected: FAIL with `ImportError: cannot import name '_wrap_words'`

- [ ] **Step 3: Write minimal implementation**

In `src/whisperx_project/outputs.py`, add this block immediately after the `segment_confidence` function (before `to_srt`):

```python
# --- subtitle line wrapping ---

_CONJUNCTIONS = frozenset(
    {
        "and",
        "or",
        "but",
        "because",
        "so",
        "which",
        "while",
        "although",
        "though",
        "however",
        "therefore",
        "when",
        "if",
        "since",
        "than",
        "that",
    }
)


def _wrap_words(
    words: list[dict],
    speaker: str | None,
    max_chars_per_line: int,
    max_lines: int,
) -> list[str]:
    """Lay word dicts into <= max_lines rendered lines, each within budget.

    The first line's budget includes the ``[SPEAKER] `` prefix when a speaker is
    present. Break points are chosen by priority: sentence end > clause
    punctuation > conjunction-led line > balanced, while avoiding 1-2 word
    orphan trailing lines. Words are atomic and are never split mid-token.
    """
    if not words:
        return []
    prefix = f"[{speaker}] " if speaker else ""
    texts = [w["word"] for w in words]
    full = " ".join(texts)
    if len(prefix) + len(full) <= max_chars_per_line:
        return [prefix + full]

    if max_lines >= 2:
        first_budget = max_chars_per_line - len(prefix)
        best: tuple[int, int] | None = None  # (score, split_index)
        for k in range(1, len(words)):
            if len(" ".join(texts[:k])) > first_budget:
                break
            if max_lines == 2 and len(" ".join(texts[k:])) > max_chars_per_line:
                continue  # remainder would not fit on a single line
            score = _score_split(words, k)
            if best is None or score > best[0]:
                best = (score, k)
        if best is not None:
            k = best[1]
            first = prefix + " ".join(texts[:k])
            rest = _wrap_words(words[k:], None, max_chars_per_line, max_lines - 1)
            return [first] + rest

    return _greedy_wrap(words, prefix, max_chars_per_line, max_lines)


def _score_split(words: list[dict], k: int) -> int:
    """Higher is a better line-break after word index k-1 (line 1 = words[:k])."""
    last = words[k - 1]["word"].rstrip()
    if last and last[-1] in ".!?":
        return 100
    if last and last[-1] in ",;:—–":
        return 80
    if k < len(words):
        nxt = words[k]["word"].lstrip().lower().rstrip(".!?,;:")
        if nxt in _CONJUNCTIONS:
            return 60
    # discourage orphan trailing lines (1-2 words)
    if len(words) - k <= 2:
        return 10
    return 40


def _greedy_wrap(
    words: list[dict],
    prefix: str,
    max_chars_per_line: int,
    max_lines: int,
) -> list[str]:
    """Fallback fill: pack greedily; never split a word; overflow only when forced."""
    lines: list[str] = []
    i = 0
    n = len(words)
    for line_index in range(max_lines):
        is_first = line_index == 0
        budget = max_chars_per_line - (len(prefix) if is_first else 0)
        line_words: list[dict] = []
        while i < n:
            trial = " ".join([w["word"] for w in line_words] + [words[i]["word"]])
            if len(trial) <= budget:
                line_words.append(words[i])
                i += 1
            else:
                break
        if not line_words and i < n:
            line_words.append(words[i])  # single over-long word
            i += 1
        lines.append((prefix if is_first else "") + " ".join(w["word"] for w in line_words))
        if i >= n:
            break
    if i < n:  # max_lines exhausted with words remaining -> append to last line
        lines[-1] = lines[-1] + " " + " ".join(w["word"] for w in words[i:])
    return lines
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_outputs.py -v -k wrap`
Expected: PASS (all 6 wrap tests)

- [ ] **Step 5: Commit**

```bash
git add src/whisperx_project/outputs.py tests/test_outputs.py
git commit -m "feat(outputs): word-level subtitle line wrapping (_wrap_words)"
```

---

### Task 2: Cue segmentation (`_resegment`, `resegment`)

**Files:**
- Modify: `src/whisperx_project/outputs.py` (add after the wrap helpers)
- Test: `tests/test_outputs.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_outputs.py`:

```python
from whisperx_project.outputs import resegment


def test_resegment_long_segment_splits_into_bounded_cues():
    # 6s of speech, one long sentence -> duration cap (7s) keeps it together but
    # char cap (84) forces a split once it exceeds two lines.
    tokens = "the quick brown fox jumps over the lazy dog and then keeps on " \
             "running down the long and winding road forever and ever today".split()
    words = [_w(t, start=0.0 + i * 0.2, end=0.2 + i * 0.2) for i, t in enumerate(tokens)]
    result = {"segments": [{"start": 0.0, "end": 0.2 * len(tokens), "text": " ".join(tokens), "words": words}]}
    cues = resegment(result)
    assert len(cues) >= 2
    for cue in cues:
        body = " ".join(cue["lines"])
        assert len(body) <= 84
        assert len(cue["lines"]) <= 2
        assert cue["end"] - cue["start"] <= 7.0 + 1e-6


def test_resegment_breaks_at_sentence_end_once_a_line_is_full():
    # First sentence ~ 48 chars (> 42), ends with '.', then a second sentence.
    s1 = "this first sentence is just long enough to fill a whole line."
    s2 = "then the second sentence begins right after a short pause."
    words = (
        [_w(t, start=i * 0.3, end=i * 0.3 + 0.25) for i, t in enumerate(s1.split())]
        + [_w(t, start=100 + i * 0.3, end=100 + i * 0.3 + 0.25) for i, t in enumerate(s2.split())]
    )
    result = {"segments": [{"start": 0.0, "end": 200.0, "text": s1 + " " + s2, "words": words}]}
    cues = resegment(result)
    assert len(cues) >= 2
    # first cue ends with the sentence-terminating word (the '.' from s1)
    assert cues[0]["lines"][-1].rstrip().endswith(".")


def test_resegment_speaker_change_forces_boundary():
    words = [
        _w("Hello", 0.0, 0.5, speaker="SPEAKER_00"),
        _w("there", 0.5, 1.0, speaker="SPEAKER_00"),
        _w("Hi", 1.0, 1.5, speaker="SPEAKER_01"),
        _w("back", 1.5, 2.0, speaker="SPEAKER_01"),
    ]
    result = {"segments": [{"start": 0.0, "end": 2.0, "text": "Hello there Hi back", "words": words}]}
    cues = resegment(result)
    assert len(cues) == 2
    assert cues[0]["speaker"] == "SPEAKER_00"
    assert cues[1]["speaker"] == "SPEAKER_01"


def test_resegment_large_gap_forces_boundary():
    words = [
        _w("first", 0.0, 0.5),
        _w("part", 0.5, 1.0),
        _w("after", 5.0, 5.5),   # 4s gap > 0.75 threshold
        _w("pause", 5.5, 6.0),
    ]
    result = {"segments": [{"start": 0.0, "end": 6.0, "text": "first part after pause", "words": words}]}
    cues = resegment(result, gap_threshold=0.75)
    assert len(cues) == 2


def test_resegment_empty_words_passthrough_verbatim():
    seg = {"id": 0, "start": 0.0, "end": 2.0, "text": "No word timings.", "speaker": None, "words": []}
    cues = resegment({"segments": [seg]})
    assert len(cues) == 1
    assert cues[0]["lines"] == ["No word timings."]


def test_resegment_min_duration_pad_and_clamp():
    # Two short words split by a SPEAKER CHANGE (otherwise adjacent words with a
    # small gap merge into one cue by design). The first cue is shorter than
    # min_duration=1.0 and would pad to t=1.0, but the second cue starts at
    # t=0.5, so the pad is clamped back so cues never overlap.
    words_a = [_w("hi", 0.0, 0.1, speaker="SPEAKER_00")]
    words_b = [_w("yo", 0.5, 0.6, speaker="SPEAKER_01")]
    result = {"segments": [
        {"start": 0.0, "end": 0.1, "text": "hi", "words": words_a},
        {"start": 0.5, "end": 0.6, "text": "yo", "words": words_b},
    ]}
    cues = resegment(result, min_duration=1.0)
    assert len(cues) == 2
    assert cues[0]["end"] == 0.5  # clamped to next cue start, not padded to 1.0
    assert cues[0]["end"] <= cues[1]["start"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_outputs.py -v -k resegment`
Expected: FAIL with `ImportError: cannot import name 'resegment'`

- [ ] **Step 3: Write minimal implementation**

In `src/whisperx_project/outputs.py`, add this block after the wrap helpers (after `_greedy_wrap`), before `to_srt`:

```python
# --- re-segmentation ---


def _is_sentence_end(word: dict) -> bool:
    t = (word.get("word") or "").rstrip()
    return bool(t) and t[-1] in ".!?"


def _cur_chars(words: list[dict]) -> int:
    return len(" ".join(w["word"] for w in words))


def _span(words: list[dict]) -> float:
    start = words[0].get("start") or 0.0
    end = words[-1].get("end") or 0.0
    return end - start


def _cue_speaker(words: list[dict]) -> str | None:
    for w in words:
        if w.get("speaker"):
            return w["speaker"]
    return None


def _finalize_cue(
    words: list[dict], max_chars_per_line: int, max_lines: int, min_duration: float
) -> dict:
    start = words[0].get("start") or 0.0
    end = words[-1].get("end") or start
    if end - start < min_duration:
        end = start + min_duration
    speaker = _cue_speaker(words)
    return {
        "start": start,
        "end": end,
        "lines": _wrap_words(words, speaker, max_chars_per_line, max_lines),
        "speaker": speaker,
    }


def _passthrough_cue(seg: dict) -> dict:
    text = (seg.get("text") or "").strip()
    speaker = seg.get("speaker")
    if speaker:
        line = f"[{speaker}] {text}" if text else f"[{speaker}]"
    else:
        line = text
    return {
        "start": seg.get("start") or 0.0,
        "end": seg.get("end") or 0.0,
        "lines": [line] if line else [],
        "speaker": speaker,
    }


def _resegment(
    result: dict,
    *,
    max_chars_per_line: int,
    max_lines: int,
    max_duration: float,
    min_duration: float,
    gap_threshold: float,
) -> list[dict]:
    cues: list[dict] = []
    cur: list[dict] = []
    cur_speaker: str | None = None  # first non-None speaker seen in cur

    def flush() -> None:
        nonlocal cur, cur_speaker
        if cur:
            cues.append(_finalize_cue(cur, max_chars_per_line, max_lines, min_duration))
        cur = []
        cur_speaker = None

    for seg in result.get("segments", []):
        raw_words = seg.get("words") or []
        if not raw_words:
            pc = _passthrough_cue(seg)
            if pc["lines"]:
                cues.append(pc)
            continue
        for raw in raw_words:
            text = (raw.get("word") or "").strip()
            if not text:
                continue
            w = {
                "word": text,
                "start": raw.get("start"),
                "end": raw.get("end"),
                "speaker": raw.get("speaker"),
            }
            if cur:
                prev = cur[-1]
                speaker_change = bool(
                    cur_speaker and w["speaker"] and cur_speaker != w["speaker"]
                )
                big_gap = bool(
                    prev.get("end") is not None
                    and w["start"] is not None
                    and (w["start"] - prev["end"]) > gap_threshold
                )
                sentence_break = _is_sentence_end(prev) and _cur_chars(cur) >= max_chars_per_line
                too_long = _cur_chars(cur + [w]) > max_chars_per_line * max_lines
                too_long_dur = _span(cur + [w]) > max_duration
                if speaker_change or big_gap or sentence_break or too_long or too_long_dur:
                    flush()
            if not cur:
                cur_speaker = w["speaker"]
            elif cur_speaker is None and w["speaker"]:
                cur_speaker = w["speaker"]
            cur.append(w)
    flush()

    # clamp any min-duration padding so cues never overlap their successor
    for i in range(len(cues) - 1):
        if cues[i]["end"] > cues[i + 1]["start"]:
            cues[i]["end"] = cues[i + 1]["start"]
    return cues


def resegment(
    result: dict,
    *,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> list[dict]:
    """Re-cut WhisperX segments into broadcast-style subtitle cues.

    Returns a list of ``{"start", "end", "lines", "speaker"}`` cues.
    """
    return _resegment(
        result,
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
        max_duration=max_duration,
        min_duration=min_duration,
        gap_threshold=gap_threshold,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_outputs.py -v -k resegment`
Expected: PASS (all 6 resegment tests)

- [ ] **Step 5: Commit**

```bash
git add src/whisperx_project/outputs.py tests/test_outputs.py
git commit -m "feat(outputs): word-timed cue re-segmentation (resegment)"
```

---

### Task 3: `to_srt` default-on + shared renderer + raw escape hatch

**Files:**
- Modify: `src/whisperx_project/outputs.py` (`to_srt`, add `_raw_cues`)
- Test: `tests/test_outputs.py` (update fixture, add regression pin)

- [ ] **Step 1: Update the diarized fixture for word/text consistency**

In `tests/test_outputs.py`, in the `sample_result` fixture, change the first word's text from `"Hello,"` to `"Hello"` so the word-joined text matches the segment `"text"`:

```python
                    {"word": "Hello", "start": 0.0, "end": 0.5, "score": 0.97, "speaker": "SPEAKER_00"},
```

- [ ] **Step 2: Write the failing tests**

Add to `tests/test_outputs.py`:

```python
def test_to_srt_resegments_by_default(sample_result):
    # Default now re-segments; the short sample collapses to one well-formed cue.
    srt = outputs.to_srt(sample_result)
    assert srt == "1\n00:00:00,000 --> 00:00:02,510\n[SPEAKER_00] Hello world.\n"


def test_to_srt_raw_reproduces_legacy_one_cue_per_segment():
    result = {"segments": [
        {"id": 0, "start": 0.0, "end": 18.5, "text": "One very long segment that used to be a single huge line.",
         "speaker": None, "words": []},
    ]}
    srt = outputs.to_srt(result, resegment=False)
    assert srt == (
        "1\n00:00:00,000 --> 00:00:18,500\n"
        "One very long segment that used to be a single huge line.\n"
    )


def test_to_srt_raw_with_speaker_prefix():
    result = {"segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hi.", "speaker": "SPEAKER_00", "words": []}]}
    assert outputs.to_srt(result, resegment=False) == "1\n00:00:00,000 --> 00:00:01,000\n[SPEAKER_00] Hi.\n"


def test_to_srt_indices_sequential_and_nonoverlapping():
    tokens = ("the quick brown fox jumps over the lazy dog " * 3).split()
    words = [_w(t, start=i * 0.3, end=i * 0.3 + 0.25) for i, t in enumerate(tokens)]
    result = {"segments": [{"start": 0.0, "end": 10.0, "text": " ".join(tokens), "words": words}]}
    srt = outputs.to_srt(result)
    blocks = srt.strip().split("\n\n")
    indices = [int(b.split("\n")[0]) for b in blocks]
    assert indices == list(range(1, len(indices) + 1))
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_outputs.py -v -k "to_srt_resegments or to_srt_raw or to_srt_indices"`
Expected: FAIL — `to_srt() got an unexpected keyword argument 'resegment'` (and the default path still emits the old format).

- [ ] **Step 4: Replace `to_srt` and add `_raw_cues`**

In `src/whisperx_project/outputs.py`, replace the entire existing `to_srt` function with:

```python
def _raw_cues(result: dict) -> list[dict]:
    """One cue per WhisperX segment, verbatim (the legacy / --raw-segments path)."""
    return [_passthrough_cue(seg) for seg in result.get("segments", [])]


def to_srt(
    result: dict,
    *,
    resegment: bool = True,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> str:
    """Render ``result`` as an SRT string.

    By default, segments are re-cut into well-formed cues (see :func:`resegment`).
    Pass ``resegment=False`` for the legacy one-cue-per-segment output.
    """
    if resegment:
        cues = _resegment(
            result,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
            max_duration=max_duration,
            min_duration=min_duration,
            gap_threshold=gap_threshold,
        )
    else:
        cues = _raw_cues(result)

    blocks = []
    for index, cue in enumerate(cues, start=1):
        body = "\n".join(cue["lines"])
        blocks.append(f"{index}\n{format_ts(cue['start'])} --> {format_ts(cue['end'])}\n{body}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")
```

- [ ] **Step 5: Run the full outputs test suite**

Run: `uv run pytest tests/test_outputs.py -v`
Expected: PASS — all existing tests (now exercising the new default) plus the four new ones.

- [ ] **Step 6: Commit**

```bash
git add src/whisperx_project/outputs.py tests/test_outputs.py
git commit -m "feat(outputs): to_srt re-segments by default with --raw-segments escape hatch"
```

---

### Task 4: `write_outputs` forwards SRT options

**Files:**
- Modify: `src/whisperx_project/outputs.py` (`write_outputs`)
- Test: `tests/test_outputs.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_outputs.py`:

```python
def test_write_outputs_raw_segments_flag(tmp_path, sample_result):
    base = tmp_path / "clip"
    srt_path, _ = outputs.write_outputs(sample_result, base, resegment=False)
    # legacy path: short segment -> one cue, text verbatim
    assert "[SPEAKER_00] Hello world." in srt_path.read_text(encoding="utf-8")


def test_write_outputs_max_chars_override(tmp_path):
    tokens = ("the quick brown fox jumps over the lazy dog " * 2).split()
    words = [_w(t, start=i * 0.3, end=i * 0.3 + 0.25) for i, t in enumerate(tokens)]
    result = {"segments": [{"start": 0.0, "end": 6.0, "text": " ".join(tokens), "words": words}]}
    base = tmp_path / "clip"
    srt_path, _ = outputs.write_outputs(result, base, max_chars_per_line=15, max_lines=2)
    for block in srt_path.read_text(encoding="utf-8").strip().split("\n\n"):
        body = " ".join(block.split("\n")[2:])
        assert len(body) <= 30  # 15 chars/line * 2 lines
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_outputs.py -v -k "write_outputs_raw or write_outputs_max_chars"`
Expected: FAIL — `write_outputs() got an unexpected keyword argument 'resegment'`.

- [ ] **Step 3: Update `write_outputs`**

In `src/whisperx_project/outputs.py`, replace the existing `write_outputs` with:

```python
def write_outputs(
    result: dict,
    base_path: str | Path,
    *,
    resegment: bool = True,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> tuple[Path, Path]:
    """Write <base>.srt and <base>.json. Returns (srt_path, json_path).

    SRT formatting kwargs are forwarded to :func:`to_srt`.
    """
    base = Path(base_path)
    srt_path = base.with_suffix(".srt")
    json_path = base.with_suffix(".json")
    srt_path.write_text(
        to_srt(
            result,
            resegment=resegment,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
            max_duration=max_duration,
            min_duration=min_duration,
            gap_threshold=gap_threshold,
        ),
        encoding="utf-8",
    )
    json_path.write_text(to_json(result), encoding="utf-8")
    return srt_path, json_path
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_outputs.py -v`
Expected: PASS — full outputs suite green.

- [ ] **Step 5: Commit**

```bash
git add src/whisperx_project/outputs.py tests/test_outputs.py
git commit -m "feat(outputs): write_outputs forwards SRT re-segmentation options"
```

---

### Task 5: CLI flags (`--raw-segments`, `--max-chars`, `--max-lines`, `--max-duration`)

**Files:**
- Modify: `src/whisperx_project/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_cli.py`:

```python
def test_parser_subtitle_flags_default():
    ns = cli.build_parser().parse_args(["clip.wav"])
    assert ns.raw_segments is False
    assert ns.max_chars == 42
    assert ns.max_lines == 2
    assert ns.max_duration == 7.0


def test_parser_raw_segments_and_overrides():
    ns = cli.build_parser().parse_args(
        ["clip.wav", "--raw-segments", "--max-chars", "21", "--max-lines", "1", "--max-duration", "5"]
    )
    assert ns.raw_segments is True
    assert ns.max_chars == 21
    assert ns.max_lines == 1
    assert ns.max_duration == 5.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cli.py -v -k "subtitle_flags or raw_segments"`
Expected: FAIL — `AttributeError: Namespace has no attribute 'raw_segments'`.

- [ ] **Step 3: Add the CLI arguments and forward them**

In `src/whisperx_project/cli.py`, inside `build_parser`, add these four lines immediately after the `--batch-size` argument (before `--output-dir`):

```python
    parser.add_argument("--raw-segments", action="store_true", help="Disable subtitle re-segmentation (one cue per WhisperX segment).")
    parser.add_argument("--max-chars", type=int, default=42, help="Max characters per subtitle line (default 42).")
    parser.add_argument("--max-lines", type=int, default=2, help="Max lines per subtitle cue (default 2).")
    parser.add_argument("--max-duration", type=float, default=7.0, help="Max cue duration in seconds (default 7.0).")
```

Then, in `main`, replace the existing `write_outputs` call:

```python
    srt_path, json_path = outputs.write_outputs(result, base)
```

with:

```python
    srt_path, json_path = outputs.write_outputs(
        result,
        base,
        resegment=not args.raw_segments,
        max_chars_per_line=args.max_chars,
        max_lines=args.max_lines,
        max_duration=args.max_duration,
    )
```

- [ ] **Step 4: Run CLI tests to verify they pass**

Run: `uv run pytest tests/test_cli.py -v`
Expected: PASS — all CLI tests green.

- [ ] **Step 5: Commit**

```bash
git add src/whisperx_project/cli.py tests/test_cli.py
git commit -m "feat(cli): --raw-segments + --max-chars/--max-lines/--max-duration flags"
```

---

### Task 6: Streamlit UI toggle

**Files:**
- Modify: `src/whisperx_project/ui.py`

Streamlit UIs are exercised manually; this task has no automated test (consistent with the existing `tests/`, which has no `test_ui.py`). Verify by inspection + manual run.

- [ ] **Step 1: Add the sidebar checkbox**

In `src/whisperx_project/ui.py`, inside the `with st.sidebar:` block, add immediately after the `align = st.checkbox("Word alignment", value=True)` line:

```python
        resegment = st.checkbox("Re-segment subtitles (recommended)", value=True)
```

- [ ] **Step 2: Pass the flag through to `to_srt`**

In `src/whisperx_project/ui.py`, replace the line:

```python
        srt_text = outputs.to_srt(result)
```

with:

```python
        srt_text = outputs.to_srt(result, resegment=resegment)
```

- [ ] **Step 3: Verify the file is syntactically valid**

Run: `uv run python -c "import ast; ast.parse(open('src/whisperx_project/ui.py', encoding='utf-8').read()); print('ok')"`
Expected: prints `ok`.

- [ ] **Step 4: Manual smoke (optional, requires audio)**

Run: `uv run streamlit run src/whisperx_project/ui.py`
Upload a short clip, toggle the checkbox on/off, and confirm the SRT preview switches between re-segmented (multi-cue, wrapped) and raw (one cue per segment) output.

- [ ] **Step 5: Commit**

```bash
git add src/whisperx_project/ui.py
git commit -m "feat(ui): sidebar toggle for subtitle re-segmentation"
```

---

## Final verification

- [ ] Run the whole suite: `uv run pytest -v` — all green.
- [ ] Re-transcribe the existing fixture and eyeball the output: `uv run whisperx-transcribe tests/smoke.wav --model tiny --language en` (or the project's run command). Confirm `transcripts/smoke.srt` cues are short, wrapped, and readable; confirm `--raw-segments` restores the long-line behavior.
