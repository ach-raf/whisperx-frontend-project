"""Pure SRT/JSON formatters. No whisperx import, no I/O side effects in formatters."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

from .romaji import (
    ROMAJI_LANGUAGES,
    RomajiUnavailable,
    is_cutlet_available,
    romanize_result,
    SPACELESS_LANGUAGES,
)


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


def _resolve_resegment(resegment: bool | None, result: dict) -> bool:
    """True = re-segment; False = raw one-cue-per-segment; None = auto.

    Auto = language is NOT a spaceless script (ja/zh get raw by default).
    """
    if resegment is None:
        lang = (result.get("language") or "").lower()
        return lang not in SPACELESS_LANGUAGES
    return bool(resegment)


def _resolve_romaji(romaji: bool | None, result: dict) -> bool:
    """None = auto (on when result language is romanizable, i.e. ja); else bool."""
    if romaji is None:
        lang = (result.get("language") or "").lower()
        return lang in ROMAJI_LANGUAGES
    return bool(romaji)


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
        half = len(full) // 2
        best: tuple[int, int, int] | None = None  # (score, balance, split_index)
        for k in range(1, len(words)):
            first_len = len(" ".join(texts[:k]))
            if first_len > first_budget:
                break
            if max_lines == 2 and len(" ".join(texts[k:])) > max_chars_per_line:
                continue  # remainder would not fit on a single line
            score = _score_split(words, k)
            balance = -abs(first_len - half)  # higher = closer to midpoint = better
            if best is None or (score, balance) > (best[0], best[1]):
                best = (score, balance, k)
        if best is not None:
            k = best[2]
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


def _raw_cues(result: dict) -> list[dict]:
    """One cue per WhisperX segment, verbatim (the legacy / --raw-segments path)."""
    return [_passthrough_cue(seg) for seg in result.get("segments", [])]


def build_cues(
    result: dict,
    *,
    resegment: bool | None = None,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> list[dict]:
    """Return subtitle cues for ``result``, honoring the auto re-segment rule.

    ``resegment=None`` = auto (raw for spaceless ja/zh); ``True`` re-cuts into
    broadcast cues; ``False`` returns one cue per segment. Cue source shared by
    ``to_srt``/``to_vtt`` and the API/jobs layer.
    """
    if _resolve_resegment(resegment, result):
        return _resegment(
            result,
            max_chars_per_line=max_chars_per_line,
            max_lines=max_lines,
            max_duration=max_duration,
            min_duration=min_duration,
            gap_threshold=gap_threshold,
        )
    return _raw_cues(result)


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
    cues = build_cues(
        result,
        resegment=resegment,
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
        max_duration=max_duration,
        min_duration=min_duration,
        gap_threshold=gap_threshold,
    )

    blocks = []
    for index, cue in enumerate(cues, start=1):
        body = "\n".join(cue["lines"])
        blocks.append(f"{index}\n{format_ts(cue['start'])} --> {format_ts(cue['end'])}\n{body}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def to_json(result: dict) -> str:
    return json.dumps(result, indent=2, ensure_ascii=False)


def to_vtt(
    result: dict,
    *,
    resegment: bool | None = None,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> str:
    """Render ``result`` as a WebVTT string (``HH:MM:SS.mmm`` timestamps, ``\\n\\n`` cues)."""
    cues = build_cues(
        result,
        resegment=resegment,
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
        max_duration=max_duration,
        min_duration=min_duration,
        gap_threshold=gap_threshold,
    )

    def _vtt_ts(seconds: float | None) -> str:
        if seconds is None or seconds < 0:
            seconds = 0.0
        millis = int(round(seconds * 1000))
        hours, millis = divmod(millis, 3_600_000)
        minutes, millis = divmod(millis, 60_000)
        secs, millis = divmod(millis, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"

    blocks = ["WEBVTT"]
    for cue in cues:
        body = "\n".join(cue["lines"])
        blocks.append(f"{_vtt_ts(cue['start'])} --> {_vtt_ts(cue['end'])}\n{body}")
    return "\n\n".join(blocks) + "\n"


def to_txt(result: dict, *, joiner: str = "\n") -> str:
    """Plain-text transcript: one stripped line per WhisperX segment."""
    return joiner.join(
        ((seg.get("text") or "").strip()) for seg in result.get("segments", [])
    ).strip() + ("\n" if result.get("segments") else "")


def romaji_cues(
    result: dict,
    *,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
    max_duration: float = 7.0,
    min_duration: float = 1.0,
    gap_threshold: float = 0.75,
) -> list[dict]:
    """Romaji subtitle cues for ``result``, or ``[]`` if unavailable / not romanizable.

    Returns ``[]`` when the language isn't romanizable (non-ja), cutlet is not
    installed, or romanization fails. Romaji is always re-segmented (Latin text),
    so the 42-char wrap budget applies to the displayed (Latin) text.
    """
    lang = (result.get("language") or "").lower()
    if lang not in ROMAJI_LANGUAGES or not is_cutlet_available():
        return []
    try:
        rresult = romanize_result(result)
    except Exception:
        return []
    return build_cues(
        rresult,
        resegment=True,
        max_chars_per_line=max_chars_per_line,
        max_lines=max_lines,
        max_duration=max_duration,
        min_duration=min_duration,
        gap_threshold=gap_threshold,
    )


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
