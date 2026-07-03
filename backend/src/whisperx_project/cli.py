"""CLI: argparse flags with interactive fallback for model/language."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config, models, outputs
from .engine import TranscriptionEngine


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisperx-transcribe",
        description="Transcribe audio with WhisperX -> SRT + JSON.",
    )
    parser.add_argument("audio", nargs="?", help="Path to audio/video file.")
    parser.add_argument("--model", choices=list(models.MODEL_REGISTRY), help="Whisper model.")
    parser.add_argument("--language", help="ISO code (e.g. en), 'auto', or omit to prompt.")
    parser.add_argument("--device", choices=["cuda", "cpu"])
    parser.add_argument("--compute-type")
    parser.add_argument("--no-diarize", action="store_true", help="Disable speaker diarization.")
    parser.add_argument("--no-align", action="store_true", help="Disable word alignment.")
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--raw-segments", action="store_true", help="Disable subtitle re-segmentation (one cue per WhisperX segment).")
    parser.add_argument("--max-chars", type=int, default=42, help="Max characters per subtitle line (default 42).")
    parser.add_argument("--max-lines", type=int, default=2, help="Max lines per subtitle cue (default 2).")
    parser.add_argument("--max-duration", type=float, default=7.0, help="Max cue duration in seconds (default 7.0).")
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
    parser.add_argument("--output-dir", default=str(config.TRANSCRIPTS_DIR))
    return parser


def prompt_model(input_fn=None) -> str:
    # Resolve input lazily so tests can monkeypatch builtins.input.
    if input_fn is None:
        input_fn = input
    items = models.list_models()
    default_index = list(models.MODEL_REGISTRY).index(models.DEFAULT_MODEL) + 1
    print("Available models:")
    for i, m in enumerate(items, 1):
        status = "downloaded" if models.is_downloaded(m.key) else f"~{m.vram_gb:g} GB download"
        print(f"  {i:>2}. {m.display:<16} [{status}] {m.description}")
    while True:
        raw = input_fn(f"Select model [1-{len(items)}, default {default_index}]: ").strip()
        if not raw:
            return items[default_index - 1].key
        if raw.isdigit() and 1 <= int(raw) <= len(items):
            return items[int(raw) - 1].key
        print(f"  Please enter a number 1-{len(items)}.")


def prompt_language(input_fn=None) -> str:
    if input_fn is None:
        input_fn = input
    answer = input_fn("Language [Enter=auto-detect, or ISO code like 'en']: ").strip()
    return answer.lower() or "auto"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not args.audio:
        build_parser().print_help(sys.stderr)
        return 2

    model = args.model or prompt_model()
    language = args.language
    if language is None:
        language = prompt_language()
    language = None if language.lower() in ("", "auto") else language.lower()

    engine = TranscriptionEngine(
        model=model,
        device=args.device,
        compute_type=args.compute_type,
        language=language,
        diarize=not args.no_diarize,
        align=not args.no_align,
        batch_size=args.batch_size,
    )
    print(
        f"Transcribing {args.audio} with {model} "
        f"(device={engine.device}, compute_type={engine.compute_type})..."
    )
    result = engine.transcribe(
        args.audio, min_speakers=args.min_speakers, max_speakers=args.max_speakers
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / Path(args.audio).stem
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

    print(f"Done. language={result['language']}  duration={result['duration']}s")
    print(f"  SRT:  {srt_path}")
    print(f"  JSON: {json_path}")
    romaji_path = srt_path.with_suffix(".romaji.srt")
    if romaji_path.exists():
        print(f"  ROMAJI: {romaji_path}")
    return 0
