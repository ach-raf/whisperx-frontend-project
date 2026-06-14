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
