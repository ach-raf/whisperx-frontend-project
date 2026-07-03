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
        except Exception as exc:
            raise RomajiUnavailable(
                "cutlet is not installed. Install the 'romaji' extra: "
                "pip install cutlet fugashi unidic && python -m unidic download"
            ) from exc
        katsu = cutlet.Cutlet()           # Modified Hepburn by default
        katsu.use_foreign_spelling = True  # render recognized English loanwords in English
        _CUTLET = katsu
    return _CUTLET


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
    if i != n:
        return None  # morpheme surfaces under-covered the text -> fall back to proportional
    return out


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
        rseg["words"] = _proportional(text, seg.get("start"), seg.get("end"), katsu, seg.get("speaker"))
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
