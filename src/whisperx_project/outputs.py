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
