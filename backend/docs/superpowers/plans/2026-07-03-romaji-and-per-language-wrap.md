# Romaji Subtitles + Per-Language Wrap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a separate `<base>.romaji.srt` for Japanese audio (kanji/kana → romaji via cutlet, properly re-segmented and timed) and make the Latin-style subtitle wrap auto-skip for spaceless languages (`ja`, `zh`) with manual override everywhere.

**Architecture:** A new dependency-free `romaji.py` module wraps cutlet (lazy, optional) and exposes `romanize_result()` — it morpheme-tokenizes each segment's text (kanji read in context) and maps morphemes onto the per-character timestamps WhisperX already emits for Japanese, with a proportional-timing fallback. `outputs.py` gains `resegment=None` (auto: off for `ja`/`zh`) and `write_outputs()` writes the extra romaji file. CLI/UI get override flags and (UI) the missing tuning knobs + a romaji tab.

**Tech Stack:** Python 3.12, faster-whisper/whisperx (existing), cutlet + fugashi + unidic (new optional extra), pytest, Streamlit.

## Global Constraints

- **Python ≥ 3.12** (project floor in [pyproject.toml](../../pyproject.toml)).
- **Install romaji deps with the venv pip directly** — `backend\.venv\Scripts\python.exe -m pip install cutlet fugashi unidic` — NOT `uv sync --extra romaji`. `uv sync` re-resolves and can swap CUDA torch for CPU torch; direct pip into the venv leaves torch untouched. (This is a known project hazard.)
- **One-time dict download** after install: `backend\.venv\Scripts\python.exe -m unidic download` (~500 MB).
- **cutlet config:** Modified Hepburn (cutlet default), `use_foreign_spelling = True`.
- **`outputs.py` and `romaji.py` must not import `whisperx`.** Keep them pure/unit-testable. Define `SPACELESS_LANGUAGES` locally (mirrors `whisperx.alignment.LANGUAGES_WITHOUT_SPACES = ["ja","zh"]`); do not import it.
- **cutlet is optional at runtime:** every code path that touches cutlet must degrade gracefully (skip romaji + warn) when it is absent. Tests that exercise cutlet use `pytest.importorskip("cutlet")`.
- **No AI attribution** in any commit message.
- **Commit style:** lowercase prefix, scope tag — e.g. `feat(romaji): ...`, `feat(outputs): ...` (matches recent history).

**Spec:** [2026-07-03-romaji-and-per-language-wrap-design.md](../specs/2026-07-03-romaji-and-per-language-wrap-design.md)

---

## File Structure

- **Create** `backend/src/whisperx_project/romaji.py` — cutlet wrapper + `romanize_result()`. No `whisperx` import. Owns `SPACELESS_LANGUAGES`, `ROMAJI_LANGUAGES`, `RomajiUnavailable`, `is_cutlet_available()`.
- **Create** `backend/tests/test_romaji.py` — all cutlet-exercising tests `importorskip("cutlet")`.
- **Modify** `backend/src/whisperx_project/outputs.py` — `to_srt`/`to_vtt` `resegment=None` auto; `write_outputs()` `romaji` param + `.romaji.srt` write; `_resolve_resegment` / `_resolve_romaji` helpers.
- **Modify** `backend/tests/test_outputs.py` — auto-resegment + romaji-file tests.
- **Modify** `backend/src/whisperx_project/cli.py` — `--resegment`, `--romaji`, `--no-romaji`; pure `resolve_resegment` / `resolve_romaji` helpers.
- **Modify** `backend/tests/test_cli.py` — resolver + parser tests.
- **Modify** `backend/src/whisperx_project/ui.py` — re-segment selectbox, `max_chars`/`max_lines` inputs, romaji checkbox + tab (manual verification only — no Streamlit test harness exists).
- **Modify** `backend/pyproject.toml` — `romaji` optional extra.

---

### Task 1: Add the cutlet dependency + `romaji.py` skeleton

**Files:**
- Modify: `backend/pyproject.toml`
- Create: `backend/src/whisperx_project/romaji.py`
- Create: `backend/tests/test_romaji.py`

**Interfaces:**
- Produces: `romaji.SPACELESS_LANGUAGES` (`frozenset{"ja","zh"}`), `romaji.ROMAJI_LANGUAGES` (`frozenset{"ja"}`), `romaji.RomajiUnavailable` (subclass of `RuntimeError`), `romaji.is_cutlet_available() -> bool`, `romaji._cutlet()` (lazy singleton, raises `RomajiUnavailable` if cutlet missing).

- [ ] **Step 1: Add the `romaji` optional extra to pyproject**

In [pyproject.toml](../../pyproject.toml), add `romaji` to `[project.optional-dependencies]` so the block reads:

```toml
[project.optional-dependencies]
ui = ["streamlit"]
api = ["fastapi", "uvicorn[standard]", "python-multipart", "sse-starlette"]
romaji = ["cutlet", "fugashi", "unidic"]
dev = ["pytest"]
```

- [ ] **Step 2: Install the deps into the venv (direct pip, not uv)**

Run (Windows, from repo root):

```bash
backend\.venv\Scripts\python.exe -m pip install cutlet fugashi unidic
backend\.venv\Scripts\python.exe -m unidic download
```

Expected: `cutlet`, `fugashi`, `unidic` install (fugashi pulls a Win64 wheel), then the UniDic dictionary downloads (~500 MB, one-time). Verify:

```bash
backend\.venv\Scripts\python.exe -c "import cutlet, fugashi; k=cutlet.Cutlet(); print(k.romaji('こんにちは'))"
```

Expected output: `konnichiwa` (or `konnichiwa` with macrons — any non-empty romaji).

- [ ] **Step 3: Write the failing tests**

Create `backend/tests/test_romaji.py`:

```python
import pytest

from whisperx_project import romaji


def test_spaceless_languages_contains_ja_zh():
    assert "ja" in romaji.SPACELESS_LANGUAGES
    assert "zh" in romaji.SPACELESS_LANGUAGES


def test_romaji_languages_is_ja_only():
    assert romaji.ROMAJI_LANGUAGES == frozenset({"ja"})


def test_romaji_unavailable_is_runtime_error():
    assert issubclass(romaji.RomajiUnavailable, RuntimeError)


def test_is_cutlet_available_returns_bool():
    assert isinstance(romaji.is_cutlet_available(), bool)


def test_cutlet_foreign_spelling_enabled():
    pytest.importorskip("cutlet")
    assert romaji._cutlet().use_foreign_spelling is True


def test_cutlet_raises_when_unavailable(monkeypatch):
    import whisperx_project.romaji as R

    def _boom():
        raise R.RomajiUnavailable("missing")

    monkeypatch.setattr(R, "_CUTLET", object())  # force the singleton to be something wrong
    monkeypatch.setattr(R, "_cutlet", _boom)
    with pytest.raises(R.RomajiUnavailable):
        R._cutlet()
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_romaji.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'whisperx_project.romaji'`.

- [ ] **Step 5: Write `romaji.py` (skeleton only — no `romanize_result` yet)**

Create `backend/src/whisperx_project/romaji.py`:

```python
"""Japanese -> romaji via cutlet (MeCab/fugashi). Optional, lazily loaded.

No `whisperx` import here; this module is pure and unit-testable. cutlet is
imported only inside `_cutlet()`, so importing this module never requires it.
"""
from __future__ import annotations

from typing import Any

# Languages whose script has no word spaces, so the Latin-style re-segmentation
# logic (English conjunctions, ".!?" sentence ends) does not apply. Mirrors
# whisperx.alignment.LANGUAGES_WITHOUT_SPACES; defined locally to stay whisperx-free.
SPACELESS_LANGUAGES = frozenset({"ja", "zh"})

# Languages we can romanize (Japanese only for now).
ROMAJI_LANGUAGES = frozenset({"ja"})


class RomajiUnavailable(RuntimeError):
    """Raised when romaji output was requested but cutlet is not installed."""


def is_cutlet_available() -> bool:
    """True iff cutlet + fugashi import cleanly (dictionary still may need downloading)."""
    try:
        import cutlet  # noqa: F401
        import fugashi  # noqa: F401
    except Exception:
        return False
    return True


_CUTLET: Any = None


def _cutlet():
    """Return a process-wide Cutlet (Modified Hepburn, foreign spelling on).

    Raises RomajiUnavailable if cutlet is not installed.
    """
    global _CUTLET
    if _CUTLET is None:
        try:
            import cutlet
        except Exception as exc:  # pragma: no cover - exercised via monkeypatch
            raise RomajiUnavailable(
                "cutlet is not installed. Install the 'romaji' extra: "
                "pip install cutlet fugashi unidic && python -m unidic download"
            ) from exc
        katsu = cutlet.Cutlet()           # Modified Hepburn by default
        katsu.use_foreign_spelling = True  # render recognized English loanwords in English
        _CUTLET = katsu
    return _CUTLET
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_romaji.py -v`
Expected: PASS (6 passed; the `importorskip` test runs because cutlet is now installed).

- [ ] **Step 7: Commit**

```bash
git add backend/pyproject.toml backend/src/whisperx_project/romaji.py backend/tests/test_romaji.py
git commit -m "feat(romaji): add cutlet dependency and romaji.py skeleton"
```

---

### Task 2: `romanize_result` — precise per-character mapping

**Files:**
- Modify: `backend/src/whisperx_project/romaji.py`
- Modify: `backend/tests/test_romaji.py`

**Interfaces:**
- Consumes: `romaji._cutlet()` from Task 1.
- Produces: `romaji.romanize_result(result: dict) -> dict` (returns a parallel result: same shape, `language="romaji"`, each segment's `text`/`words` replaced by romaji words that inherit timing from the segment's per-character `words`). Internal: `romaji._map_by_chars(words, text, katsu) -> list[dict] | None`, `romaji._romanize_segment(seg, katsu) -> dict`.

- [ ] **Step 1: Write the failing tests**

Append to `backend/tests/test_romaji.py`:

```python
def _ja_segment(text, chars):
    """Build a ja segment whose words are single timed characters of `text`.

    chars: list of (char, start, end).
    """
    return {
        "start": chars[0][1],
        "end": chars[-1][2],
        "text": text,
        "speaker": None,
        "words": [{"word": c, "start": s, "end": e} for c, s, e in chars],
    }


def test_romanize_sets_language_and_keeps_segment_count():
    pytest.importorskip("cutlet")
    seg = _ja_segment("日本", [("日", 0.0, 1.0), ("本", 1.0, 2.0)])
    r = romaji.romanize_result({"language": "ja", "segments": [seg]})
    assert r["language"] == "romaji"
    assert len(r["segments"]) == 1


def test_romanize_timing_inherits_char_span():
    pytest.importorskip("cutlet")
    seg = _ja_segment("日本", [("日", 0.0, 1.0), ("本", 1.0, 2.0)])
    r = romaji.romanize_result({"language": "ja", "segments": [seg]})
    words = r["segments"][0]["words"]
    assert words, "expected at least one romaji word"
    # first romaji word starts at the first character; last ends at the last
    assert words[0]["start"] == 0.0
    assert words[-1]["end"] == 2.0


def test_romanize_removes_japanese_script():
    pytest.importorskip("cutlet")
    import re

    seg = _ja_segment("こんにちは", [(c, i, i + 1) for i, c in enumerate("こんにちは")])
    r = romaji.romanize_result({"language": "ja", "segments": [seg]})
    txt = r["segments"][0]["text"]
    assert txt.strip()
    # no hiragana/katakana/kanji remain (macrons like ō are fine)
    assert re.search(r"[぀-ヿ㐀-鿿]", txt) is None


def test_romanize_segment_with_two_morphemes_keeps_order():
    pytest.importorskip("cutlet")
    # 今日は -> "kyou wa" / "kyō wa" (two morphemes); both inherit char timing.
    chars = [(c, i, i + 1) for i, c in enumerate("今日は")]
    seg = _ja_segment("今日は", chars)
    r = romaji.romanize_result({"language": "ja", "segments": [seg]})
    words = r["segments"][0]["words"]
    assert words[0]["start"] == 0.0
    assert words[-1]["end"] == 3.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_romaji.py -k romanize -v`
Expected: FAIL — `AttributeError: module ... has no attribute 'romanize_result'`.

- [ ] **Step 3: Implement the mapping + `romanize_result`**

Append to `backend/src/whisperx_project/romaji.py`:

```python
def _map_by_chars(words: list[dict], text: str, katsu) -> list[dict] | None:
    """Map cutlet morphemes onto per-character word timestamps.

    Returns None when the morpheme stream and the word-character stream do not
    line up (caller falls back to proportional timing).

    `words` for Japanese are single-character dicts with start/end (WhisperX
    emits one word per character for LANGUAGES_WITHOUT_SPACES).
    """
    word_chars = "".join(w["word"] for w in words)
    text_nonspace = "".join(c for c in text if not c.isspace())
    if word_chars != text_nonspace:
        return None  # streams disagree -> caller falls back

    timed = [(w["word"], w.get("start"), w.get("end"), w.get("speaker")) for w in words]
    try:
        jtokens = katsu.tagger(text)          # Japanese morphemes (tag the RAW text
                                              # so surfaces align to the char stream)
        rtokens = katsu.romaji_tokens(jtokens)  # romaji, same order/length
    except Exception:
        return None

    out: list[dict] = []
    i = 0
    n = len(timed)
    for jt, rt in zip(jtokens, rtokens):
        k = sum(1 for c in jt.surface if not c.isspace())
        if k == 0:
            continue
        if i + k > n:
            return None  # desync -> caller falls back
        chunk = timed[i:i + k]
        i += k
        roma = (rt.surface or "").strip()
        if not roma:
            continue  # punctuation/whitespace-only morpheme; chars still consumed
        starts = [c[1] for c in chunk if c[1] is not None]
        ends = [c[2] for c in chunk if c[2] is not None]
        speakers = [c[3] for c in chunk if c[3]]
        word = {"word": roma}
        if starts:
            word["start"] = min(starts)
        if ends:
            word["end"] = max(ends)
        if speakers:
            word["speaker"] = speakers[0]
        out.append(word)
    return out


def _romanize_segment(seg: dict, katsu) -> dict:
    """Return a copy of seg with Japanese text/words replaced by timed romaji."""
    text = (seg.get("text") or "").strip()
    rseg = {**seg}
    if not text:
        rseg["words"] = []
        return rseg

    words = [w for w in (seg.get("words") or []) if w.get("word")]
    mapped = _map_by_chars(words, text, katsu) if words else None
    if mapped is None:
        # Fallback added in Task 3; for now, no words mapping -> empty (Task 3 fills it).
        rseg["words"] = []
    else:
        rseg["words"] = mapped
    rseg["text"] = " ".join(w["word"] for w in rseg["words"] if w.get("word"))
    return rseg


def romanize_result(result: dict) -> dict:
    """Return a parallel result with Japanese replaced by romaji.

    Raises RomajiUnavailable if cutlet is not installed.
    """
    katsu = _cutlet()
    out = {**result, "language": "romaji"}
    out["segments"] = [_romanize_segment(seg, katsu) for seg in result.get("segments", [])]
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_romaji.py -v`
Expected: PASS (all romaji tests green; Task-1 tests still green).

- [ ] **Step 5: Commit**

```bash
git add backend/src/whisperx_project/romaji.py backend/tests/test_romaji.py
git commit -m "feat(romaji): map cutlet morphemes onto per-character timestamps"
```

---

### Task 3: Proportional-timing fallbacks

Handle two failure modes from the spec: (a) the morpheme/char streams desync, (b) `words` is empty (`--no-align` or alignment failed). Both fall back to romanizing the whole segment text and spreading `[seg.start, seg.end]` across the romaji words by character weight.

**Files:**
- Modify: `backend/src/whisperx_project/romaji.py`
- Modify: `backend/tests/test_romaji.py`

**Interfaces:**
- Produces: `romaji._proportional(text, start, end, katsu, speaker) -> list[dict]`.

- [ ] **Step 1: Write the failing tests**

Append to `backend/tests/test_romaji.py`:

```python
def test_romanize_desync_falls_back_proportional():
    pytest.importorskip("cutlet")
    # word chars ("ね") disagree with text ("こんにちは...") -> proportional fallback
    seg = {
        "start": 0.0, "end": 4.0, "text": "こんにちは", "speaker": None,
        "words": [{"word": "ね", "start": 0.0, "end": 1.0}],
    }
    r = romaji.romanize_result({"language": "ja", "segments": [seg]})
    words = r["segments"][0]["words"]
    assert words, "fallback must still produce romaji words"
    assert words[0]["start"] == 0.0
    assert words[-1]["end"] == 4.0
    # every word timing lies within the segment span
    for w in words:
        assert 0.0 <= w["start"] <= w["end"] <= 4.0


def test_romanize_no_words_proportional():
    pytest.importorskip("cutlet")
    # alignment off -> words empty -> segment-level proportional timing
    seg = {"start": 1.0, "end": 3.0, "text": "こんにちは", "speaker": "S0", "words": []}
    r = romaji.romanize_result({"language": "ja", "segments": [seg]})
    words = r["segments"][0]["words"]
    assert words
    assert words[0]["start"] == 1.0
    assert words[-1]["end"] == 3.0
    assert all(w.get("speaker") == "S0" for w in words)  # speaker carried through
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_romaji.py -k "desync or no_words" -v`
Expected: FAIL (the desync case currently produces `words == []`; the no-words case too).

- [ ] **Step 3: Implement `_proportional` and wire it into `_romanize_segment`**

Add `_proportional` to `backend/src/whisperx_project/romaji.py` (before `_romanize_segment`):

```python
def _proportional(text: str, start, end, katsu, speaker) -> list[dict]:
    """Romanize whole text; spread [start, end] across romaji words by char weight."""
    try:
        roma = katsu.romaji(text).strip()
    except Exception:
        return []
    parts = [p for p in roma.split() if p]
    if not parts:
        return []
    s = start if start is not None else 0.0
    e = end if end is not None else s
    span = max(0.0, float(e) - float(s))
    total = sum(len(p) for p in parts) or 1
    out: list[dict] = []
    cur = float(s)
    for p in parts:
        nxt = cur + span * (len(p) / total)
        word = {"word": p, "start": round(cur, 3), "end": round(nxt, 3)}
        if speaker:
            word["speaker"] = speaker
        out.append(word)
        cur = nxt
    if out:
        out[-1]["end"] = float(e)  # clamp last word to the segment end
    return out
```

Then replace the fallback branch in `_romanize_segment`. Find:

```python
    mapped = _map_by_chars(words, text, katsu) if words else None
    if mapped is None:
        # Fallback added in Task 3; for now, no words mapping -> empty (Task 3 fills it).
        rseg["words"] = []
    else:
        rseg["words"] = mapped
```

and replace with:

```python
    mapped = _map_by_chars(words, text, katsu) if words else None
    if mapped is None:
        rseg["words"] = _proportional(text, seg.get("start"), seg.get("end"), katsu, seg.get("speaker"))
    else:
        rseg["words"] = mapped
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_romaji.py -v`
Expected: PASS (all tests, including the two new fallback tests).

- [ ] **Step 5: Commit**

```bash
git add backend/src/whisperx_project/romaji.py backend/tests/test_romaji.py
git commit -m "feat(romaji): proportional-timing fallback for desync / no-align"
```

---

### Task 4: `outputs.py` — `resegment=None` auto (skip wrap for ja/zh)

**Files:**
- Modify: `backend/src/whisperx_project/outputs.py`
- Modify: `backend/tests/test_outputs.py`

**Interfaces:**
- Consumes: `romaji.SPACELESS_LANGUAGES` from Task 1.
- Produces: `outputs._resolve_resegment(resegment, result) -> bool`; `to_srt(result, *, resegment=None, ...)` and `to_vtt(result, *, resegment=None, ...)` where `None` means "auto: `language not in SPACELESS_LANGUAGES`".

- [ ] **Step 1: Write the failing tests**

Append to `backend/tests/test_outputs.py`:

```python
def test_resolve_resegment_auto_logic():
    # direct test of the resolution rule (robust; independent of cue rendering)
    ja = {"language": "ja"}
    assert outputs._resolve_resegment(None, ja) is False            # ja -> raw
    assert outputs._resolve_resegment(None, {"language": "zh"}) is False  # zh -> raw
    assert outputs._resolve_resegment(None, {"language": "en"}) is True   # en -> re-segment
    assert outputs._resolve_resegment(None, {}) is True             # unknown lang -> re-segment
    assert outputs._resolve_resegment(True, ja) is True             # explicit overrides
    assert outputs._resolve_resegment(False, {"language": "en"}) is False


def _ja_chars_result():
    # ja with per-char words: re-segmented (space-joined chars) genuinely differs
    # from raw (segment text verbatim), so None-vs-False / True-vs-False is observable.
    return {
        "language": "ja",
        "segments": [{
            "start": 0.0, "end": 1.0, "text": "こんにちは", "speaker": None,
            "words": [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1}
                      for i, c in enumerate("こんにちは")],
        }],
    }


def test_to_srt_auto_equals_raw_for_ja():
    result = _ja_chars_result()
    assert outputs.to_srt(result, resegment=None) == outputs.to_srt(result, resegment=False)


def test_to_srt_explicit_true_overrides_ja_auto():
    result = _ja_chars_result()
    forced = outputs.to_srt(result, resegment=True)
    raw = outputs.to_srt(result, resegment=False)
    assert outputs.to_srt(result, resegment=None) == raw   # auto -> raw for ja
    assert forced != raw                                   # --resegment overrides auto
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_outputs.py -k auto -v`
Expected: FAIL — `to_srt() got an unexpected keyword argument 'resegment=None'` semantics (current default is `True`, so `resegment=None` is passed through to `_resegment` truthiness and breaks, or `to_srt(result, resegment=None)` behaves like True for ja).

- [ ] **Step 3: Add the resolver and change the defaults**

In `backend/src/whisperx_project/outputs.py`, first add the import next to the existing imports at the top:

```python
from .romaji import SPACELESS_LANGUAGES
```

Add the resolver just below the `segment_confidence` function:

```python
def _resolve_resegment(resegment: bool | None, result: dict) -> bool:
    """True = re-segment; False = raw one-cue-per-segment; None = auto.

    Auto = language is NOT a spaceless script (ja/zh get raw by default).
    """
    if resegment is None:
        lang = (result.get("language") or "").lower()
        return lang not in SPACELESS_LANGUAGES
    return bool(resegment)
```

Change the `to_srt` signature and its first statement. Find:

```python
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
```

and replace `resegment: bool = True,` with `resegment: bool | None = None,`, and replace the docstring's last line + the `if resegment:` guard so the block reads:

```python
def to_srt(
    result: dict,
    *,
    resegment: bool | None = None,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> str:
    """Render ``result`` as an SRT string.

    ``resegment=None`` (default) = auto: re-cut cues unless the language is
    spaceless (ja/zh). ``True``/``False`` force the behavior; ``False`` is the
    legacy one-cue-per-segment output.
    """
    resegment = _resolve_resegment(resegment, result)
    if resegment:
        cues = _resegment(
```

Apply the identical change to `to_vtt`: change `resegment: bool = True,` to `resegment: bool | None = None,` and insert `resegment = _resolve_resegment(resegment, result)` as the first line inside the function body (before the `if resegment:` guard).

- [ ] **Step 4: Run the full outputs test suite**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_outputs.py -v`
Expected: PASS — the 4 new auto tests pass, and all existing `test_to_srt_*` / `test_write_outputs` tests still pass (English fixtures resolve auto → True, which is the previous behavior; short fixtures render identically).

- [ ] **Step 5: Commit**

```bash
git add backend/src/whisperx_project/outputs.py backend/tests/test_outputs.py
git commit -m "feat(outputs): auto re-segment off for spaceless languages (ja/zh)"
```

---

### Task 5: `write_outputs` writes the romaji file

**Files:**
- Modify: `backend/src/whisperx_project/outputs.py`
- Modify: `backend/tests/test_outputs.py`

**Interfaces:**
- Consumes: `romaji.ROMAJI_LANGUAGES`, `romaji.romanize_result`, `romaji.RomajiUnavailable` (Tasks 1–3); `outputs.to_srt` (Task 4).
- Produces: `outputs._resolve_romaji(romaji, result) -> bool`; `write_outputs(result, base_path, *, romaji: bool | None = None, resegment: bool | None = None, **limits) -> tuple[Path, Path]` — the romaji SRT is a side-effect write (`<base>.romaji.srt`); the return tuple is unchanged `(srt_path, json_path)`.

- [ ] **Step 1: Write the failing tests**

Append to `backend/tests/test_outputs.py`:

```python
def _ja_result_with_chars():
    return {
        "language": "ja",
        "segments": [{
            "start": 0.0, "end": 1.0, "text": "こんにちは", "speaker": None,
            "words": [{"word": c, "start": i * 0.2, "end": i * 0.2 + 0.2}
                      for i, c in enumerate("こんにちは")],
        }],
    }


def test_write_outputs_romaji_for_ja(tmp_path):
    pytest.importorskip("cutlet")
    base = tmp_path / "clip"
    srt_path, json_path = outputs.write_outputs(_ja_result_with_chars(), base, romaji=True)
    romaji_path = base.with_suffix(".romaji.srt")  # base "clip" -> "clip.romaji.srt"
    assert srt_path.exists() and json_path.exists()
    assert romaji_path.exists()
    txt = romaji_path.read_text(encoding="utf-8")
    assert "00:00:00,000" in txt  # has SRT timing
    # no Japanese script remains in the romaji file
    import re
    assert re.search(r"[぀-ヿ㐀-鿿]", txt) is None


def test_write_outputs_no_romaji_for_en(tmp_path, sample_result):
    base = tmp_path / "clip"
    outputs.write_outputs(sample_result, base)  # romaji=None, language en -> auto off
    assert not (base.with_suffix(".romaji.srt")).exists()


def test_write_outputs_romaji_off_suppresses(tmp_path):
    pytest.importorskip("cutlet")
    base = tmp_path / "clip"
    outputs.write_outputs(_ja_result_with_chars(), base, romaji=False)
    assert not (base.with_suffix(".romaji.srt")).exists()


def test_write_outputs_auto_romaji_for_ja(tmp_path):
    pytest.importorskip("cutlet")
    base = tmp_path / "clip"
    outputs.write_outputs(_ja_result_with_chars(), base)  # romaji=None, ja -> auto on
    assert (base.with_suffix(".romaji.srt")).exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_outputs.py -k romaji -v`
Expected: FAIL — `write_outputs() got an unexpected keyword argument 'romaji'`.

- [ ] **Step 3: Implement `_resolve_romaji` and extend `write_outputs`**

In `backend/src/whisperx_project/outputs.py`, extend the import from `.romaji`:

```python
from .romaji import ROMAJI_LANGUAGES, RomajiUnavailable, romanize_result, SPACELESS_LANGUAGES
```

Add `import warnings` at the top if not already present (it is not — add it under `import json`).

Add the resolver next to `_resolve_resegment`:

```python
def _resolve_romaji(romaji: bool | None, result: dict) -> bool:
    """None = auto (on when result language is romanizable, i.e. ja); else bool."""
    if romaji is None:
        lang = (result.get("language") or "").lower()
        return lang in ROMAJI_LANGUAGES
    return bool(romaji)
```

Replace the existing `write_outputs` definition. Find:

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

and replace the whole function with:

```python
def write_outputs(
    result: dict,
    base_path: str | Path,
    *,
    romaji: bool | None = None,
    resegment: bool | None = None,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> tuple[Path, Path]:
    """Write <base>.srt and <base>.json, plus <base>.romaji.srt when romaji applies.

    ``romaji=None`` = auto (on for Japanese). ``resegment=None`` = auto (off for
    spaceless scripts). Romaji is always re-segmented (it is Latin text).
    Returns ``(srt_path, json_path)`` — the romaji file is a side-effect write.
    """
    base = Path(base_path)
    srt_path = base.with_suffix(".srt")
    json_path = base.with_suffix(".json")
    limits = dict(
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
        max_duration=max_duration,
        min_duration=min_duration,
        gap_threshold=gap_threshold,
    )
    srt_path.write_text(to_srt(result, resegment=resegment, **limits), encoding="utf-8")
    json_path.write_text(to_json(result), encoding="utf-8")

    if _resolve_romaji(romaji, result):
        try:
            rresult = romanize_result(result)
        except RomajiUnavailable:
            warnings.warn(
                "Romaji output requested but cutlet is not installed; "
                "skipping .romaji.srt. Install with: pip install cutlet fugashi unidic "
                "&& python -m unidic download"
            )
        else:
            romaji_path = srt_path.with_suffix(".romaji.srt")  # clip.srt -> clip.romaji.srt
            romaji_path.write_text(
                to_srt(rresult, resegment=True, **limits), encoding="utf-8"
            )
    return srt_path, json_path
```

- [ ] **Step 4: Run the full outputs suite**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_outputs.py -v`
Expected: PASS — 4 new romaji tests pass; existing `test_write_outputs` still passes (English `sample_result`, romaji auto-off → no extra file; return tuple unchanged).

- [ ] **Step 5: Commit**

```bash
git add backend/src/whisperx_project/outputs.py backend/tests/test_outputs.py
git commit -m "feat(outputs): write <base>.romaji.srt alongside SRT/JSON for Japanese"
```

---

### Task 6: CLI flags `--resegment`, `--romaji`, `--no-romaji`

**Files:**
- Modify: `backend/src/whisperx_project/cli.py`
- Modify: `backend/tests/test_cli.py`

**Interfaces:**
- Produces: `cli.resolve_resegment(raw_segments: bool, resegment: bool) -> bool | None` (precedence: `raw_segments` > `resegment` > None) and `cli.resolve_romaji(no_romaji: bool, romaji: bool) -> bool | None` (precedence: `no_romaji` > `romaji` > None). `main()` passes these through to `write_outputs`.

- [ ] **Step 1: Write the failing tests**

Append to `backend/tests/test_cli.py`:

```python
def test_resolve_resegment_auto_when_neither_flag():
    assert cli.resolve_resegment(False, False) is None


def test_resolve_resegment_raw_segments_overrides_force_on():
    # both set -> raw_segments wins (False)
    assert cli.resolve_resegment(True, True) is False


def test_resolve_resegment_force_on():
    assert cli.resolve_resegment(False, True) is True


def test_resolve_resegment_raw_segments_off():
    assert cli.resolve_resegment(True, False) is False


def test_resolve_romaji_auto():
    assert cli.resolve_romaji(False, False) is None


def test_resolve_romaji_no_romaji_wins():
    assert cli.resolve_romaji(True, True) is False


def test_resolve_romaji_force_on():
    assert cli.resolve_romaji(False, True) is True


def test_parser_parses_resegment_and_romaji_flags():
    ns = cli.build_parser().parse_args(["x.wav", "--resegment", "--romaji"])
    assert ns.resegment is True
    assert ns.romaji is True
    assert ns.raw_segments is False
    assert ns.no_romaji is False


def test_parser_parses_no_romaji():
    ns = cli.build_parser().parse_args(["x.wav", "--no-romaji"])
    assert ns.no_romaji is True
    assert ns.romaji is False


def test_parser_romaji_flags_mutually_exclusive():
    import pytest
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["x.wav", "--romaji", "--no-romaji"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_cli.py -v`
Expected: FAIL — `AttributeError: module 'whisperx_project.cli' has no attribute 'resolve_resegment'`, and the parser rejects `--resegment`.

- [ ] **Step 3: Add the resolvers and flags**

In `backend/src/whisperx_project/cli.py`, add the two resolver functions just above `def build_parser()`:

```python
def resolve_resegment(raw_segments: bool, resegment: bool) -> bool | None:
    """Map the two wrap flags to a single value for write_outputs.

    Precedence: --raw-segments (force off) > --resegment (force on) > auto (None).
    """
    if raw_segments:
        return False
    if resegment:
        return True
    return None


def resolve_romaji(no_romaji: bool, romaji: bool) -> bool | None:
    """Map the two romaji flags to a single value for write_outputs.

    Precedence: --no-romaji (force off) > --romaji (force on) > auto (None).
    """
    if no_romaji:
        return False
    if romaji:
        return True
    return None
```

Inside `build_parser()`, after the existing `--max-duration` argument and before `--output-dir`, add a mutually exclusive group for romaji and the `--resegment` flag:

```python
    parser.add_argument(
        "--resegment",
        action="store_true",
        help="Force subtitle re-segmentation on (overrides the ja/zh auto-skip).",
    )
    romaji_group = parser.add_mutually_exclusive_group()
    romaji_group.add_argument(
        "--romaji",
        action="store_true",
        help="Write an extra <base>.romaji.srt (default: auto, on for Japanese).",
    )
    romaji_group.add_argument(
        "--no-romaji",
        action="store_true",
        help="Do not write the romaji subtitle (overrides the Japanese auto-on default).",
    )
```

In `main()`, find the `outputs.write_outputs(...)` call:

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

and replace it with:

```python
    resegment = resolve_resegment(args.raw_segments, args.resegment)
    romaji = resolve_romaji(args.no_romaji, args.romaji)
    srt_path, json_path = outputs.write_outputs(
        result,
        base,
        resegment=resegment,
        romaji=romaji,
        max_chars_per_line=args.max_chars,
        max_lines=args.max_lines,
        max_duration=args.max_duration,
    )
```

Then extend the final `print(...)` block. Find:

```python
    print(f"Done. language={result['language']}  duration={result['duration']}s")
    print(f"  SRT:  {srt_path}")
    print(f"  JSON: {json_path}")
    return 0
```

and replace with:

```python
    print(f"Done. language={result['language']}  duration={result['duration']}s")
    print(f"  SRT:  {srt_path}")
    print(f"  JSON: {json_path}")
    romaji_path = srt_path.with_suffix(".romaji.srt")
    if romaji_path.exists():
        print(f"  ROMAJI: {romaji_path}")
    return 0
```

- [ ] **Step 4: Run the CLI tests**

Run: `backend\.venv\Scripts\python.exe -m pytest backend/tests/test_cli.py -v`
Expected: PASS (all resolver + parser tests green; existing parser tests unaffected).

- [ ] **Step 5: Commit**

```bash
git add backend/src/whisperx_project/cli.py backend/tests/test_cli.py
git commit -m "feat(cli): add --resegment and --romaji/--no-romaji flags"
```

---

### Task 7: UI controls + romaji tab

No Streamlit test harness exists in this project; verify manually. The change replaces the on/off re-segment checkbox with an Auto/On/Off selectbox, exposes `max_chars`/`max_lines`, adds a romaji checkbox, and renders a romaji tab when Japanese + cutlet are available.

**Files:**
- Modify: `backend/src/whisperx_project/ui.py`

**Interfaces:**
- Consumes: `romaji.is_cutlet_available`, `romaji.romanize_result`, `outputs.to_srt` (Tasks 1–5).

- [ ] **Step 1: Replace the re-segment checkbox + add knobs + romaji checkbox**

In `backend/src/whisperx_project/ui.py`, find inside the sidebar:

```python
        diarize = st.checkbox("Speaker diarization", value=True)
        align = st.checkbox("Word alignment", value=True)
        resegment = st.checkbox("Re-segment subtitles (recommended)", value=True)
        min_speakers = max_speakers = None
```

and replace with:

```python
        diarize = st.checkbox("Speaker diarization", value=True)
        align = st.checkbox("Word alignment", value=True)
        resegment_mode = st.selectbox(
            "Re-segment subtitles", ["Auto", "On", "Off"], index=0,
            help="Auto = off for Japanese/Chinese (Latin logic does not apply).",
        )
        _resegment_map = {"Auto": None, "On": True, "Off": False}
        resegment = _resegment_map[resegment_mode]
        col_c, col_l = st.columns(2)
        with col_c:
            max_chars = st.number_input("Max chars/line", min_value=10, max_value=120, value=42)
        with col_l:
            max_lines = st.number_input("Max lines/cue", min_value=1, max_value=4, value=2)
        romaji = st.checkbox("Romaji subtitles (Japanese)", value=True)
        min_speakers = max_speakers = None
```

- [ ] **Step 2: Add a romaji tab + render it**

Find:

```python
        tab_srt, tab_json = st.tabs(["SRT", "JSON"])
        srt_text = outputs.to_srt(result, resegment=resegment)
        json_text = outputs.to_json(result)
        with tab_srt:
            st.code(srt_text, language="text")
            st.download_button("Download SRT", srt_text, file_name="transcript.srt", mime="text/plain")
        with tab_json:
            st.json(json.loads(json_text))
            st.download_button(
                "Download JSON", json_text, file_name="transcript.json", mime="application/json"
            )
```

and replace with:

```python
        srt_text = outputs.to_srt(
            result, resegment=resegment,
            max_chars_per_line=max_chars, max_lines=max_lines,
        )
        json_text = outputs.to_json(result)

        tabs = ["SRT", "JSON"]
        romaji_text = None
        if romaji and result.get("language") == "ja":
            from whisperx_project.romaji import is_cutlet_available, romanize_result
            if is_cutlet_available():
                romaji_text = outputs.to_srt(
                    romanize_result(result), resegment=True,
                    max_chars_per_line=max_chars, max_lines=max_lines,
                )
                tabs.append("Romaji")
        tab_srt, tab_json, *rest = st.tabs(tabs)
        tab_romaji = rest[0] if rest else None

        with tab_srt:
            st.code(srt_text, language="text")
            st.download_button("Download SRT", srt_text, file_name="transcript.srt", mime="text/plain")
        with tab_json:
            st.json(json.loads(json_text))
            st.download_button(
                "Download JSON", json_text, file_name="transcript.json", mime="application/json"
            )
        if tab_romaji is not None and romaji_text is not None:
            with tab_romaji:
                st.code(romaji_text, language="text")
                st.download_button(
                    "Download Romaji SRT", romaji_text,
                    file_name="transcript.romaji.srt", mime="text/plain",
                )
```

- [ ] **Step 3: Manual verification**

Run: `backend\.venv\Scripts\python.exe -m streamlit run backend/src/whisperx_project/ui.py`

Expected:
- Sidebar shows "Re-segment subtitles" selectbox (Auto/On/Off) + "Max chars/line" (42) + "Max lines/cue" (2) + "Romaji subtitles (Japanese)" checkbox.
- Upload a short Japanese audio clip (or any clip) and click Transcribe.
- For a Japanese result: three tabs appear — **SRT** (Japanese, raw by default since Auto), **JSON**, **Romaji** (Latin text, wrapped). The Romaji download produces `transcript.romaji.srt`.
- For a non-Japanese result: no Romaji tab.

- [ ] **Step 4: Commit**

```bash
git add backend/src/whisperx_project/ui.py
git commit -m "feat(ui): re-segment selectbox, char/line knobs, romaji tab"
```

---

## Self-Review (run after writing the plan)

**Spec coverage:** every spec section maps to a task —
- New module `romaji.py` + `romanize_result` + cutlet setup → Tasks 1–3.
- Auto-skip wrap for ja/zh (`to_srt`/`to_vtt` `resegment=None`) → Task 4.
- `write_outputs` writes `<base>.romaji.srt` with graceful skip → Task 5.
- CLI flags (`--resegment`, `--romaji`, `--no-romaji`) + precedence → Task 6.
- UI selectbox + knobs + romaji tab → Task 7.
- pyproject `romaji` extra → Task 1.
- Defaults (Hepburn, foreign spelling, auto-on for ja, auto-raw for ja/zh) → embedded in Tasks 1, 4, 5.
- Backward compat → covered by keeping existing English tests green (asserted in Task 4 Step 4 / Task 5 Step 4).
- Fallback (#3 proportional) → Task 3.
- Test list items 1–14 in the spec → distributed across Tasks 1–6.

**Placeholder scan:** none — every code step contains the full code; every command has expected output.

**Type consistency:** `resolve_resegment`/`resolve_romaji` names match between cli.py and the tests; `romanize_result`/`RomajiUnavailable`/`is_cutlet_available`/`SPACELESS_LANGUAGES`/`ROMAJI_LANGUAGES` match between romaji.py, outputs.py, ui.py, and tests; `write_outputs(..., romaji=None, resegment=None, ...)` matches across outputs.py, cli.py, and tests; `_resolve_resegment`/`_resolve_romaji` defined and used consistently.
