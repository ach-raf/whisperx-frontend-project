import json

import pytest

from whisperx_project import outputs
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


@pytest.fixture
def sample_result():
    return {
        "audio": "clip.wav",
        "language": "en",
        "model": "large-v3",
        "diarized": True,
        "duration": 2.51,
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 2.51,
                "text": "Hello world.",
                "speaker": "SPEAKER_00",
                "confidence": 0.94,
                "words": [
                    {"word": "Hello", "start": 0.0, "end": 0.5, "score": 0.97, "speaker": "SPEAKER_00"},
                    {"word": "world.", "start": 0.6, "end": 2.51, "score": 0.91, "speaker": "SPEAKER_00"},
                ],
            }
        ],
    }


def test_format_ts_zero():
    assert outputs.format_ts(0.0) == "00:00:00,000"


def test_format_ts_minutes():
    assert outputs.format_ts(3661.5) == "01:01:01,500"


def test_format_ts_negative_clamped():
    assert outputs.format_ts(-5.0) == "00:00:00,000"


def test_segment_confidence_mean():
    assert outputs.segment_confidence([{"score": 0.90}, {"score": 0.50}]) == pytest.approx(0.70)


def test_segment_confidence_empty():
    assert outputs.segment_confidence([]) is None


def test_segment_confidence_no_scores():
    assert outputs.segment_confidence([{"word": "x"}]) is None


def test_to_srt_diarized(sample_result):
    srt = outputs.to_srt(sample_result)
    assert srt == "1\n00:00:00,000 --> 00:00:02,510\n[SPEAKER_00] Hello world.\n"


def test_to_srt_no_speaker():
    result = {"segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": "Hi.", "speaker": None, "words": []}]}
    assert outputs.to_srt(result) == "1\n00:00:00,000 --> 00:00:01,000\nHi.\n"


def test_to_srt_empty():
    assert outputs.to_srt({"segments": []}) == ""


def test_to_srt_multi_segment_indexing():
    result = {"segments": [
        {"start": 0.0, "end": 1.0, "text": "a", "speaker": None, "words": []},
        {"start": 1.0, "end": 2.0, "text": "b", "speaker": None, "words": []},
    ]}
    srt = outputs.to_srt(result)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,000\na\n\n2\n00:00:01,000 --> 00:00:02,000\nb\n")


def test_to_json_roundtrip(sample_result):
    parsed = json.loads(outputs.to_json(sample_result))
    assert parsed["language"] == "en"
    assert parsed["segments"][0]["confidence"] == 0.94


def test_to_json_ensure_ascii_not_escaped(sample_result):
    result = {**sample_result, "segments": [{**sample_result["segments"][0], "text": "café résumé"}]}
    assert "café" in outputs.to_json(result)


def test_write_outputs(tmp_path, sample_result):
    base = tmp_path / "clip"
    srt_path, json_path = outputs.write_outputs(sample_result, base)
    assert srt_path == base.with_suffix(".srt")
    assert json_path == base.with_suffix(".json")
    assert srt_path.exists() and json_path.exists()
    assert "00:00:00,000" in srt_path.read_text(encoding="utf-8")
    assert json.loads(json_path.read_text(encoding="utf-8"))["language"] == "en"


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


# --- build_cues / romaji_cues (API + jobs cue source) ---


def test_build_cues_auto_raw_for_ja():
    r = _ja_chars_result()
    # auto (None) for ja == raw (False)
    assert outputs.build_cues(r, resegment=None) == outputs.build_cues(r, resegment=False)


def test_build_cues_auto_resegment_for_en(sample_result):
    # auto (None) for en == resegment (True)
    assert outputs.build_cues(sample_result, resegment=None) == outputs.build_cues(sample_result, resegment=True)


def test_build_cues_explicit_true_overrides_ja_auto():
    r = _ja_chars_result()
    forced = outputs.build_cues(r, resegment=True)
    auto = outputs.build_cues(r, resegment=None)
    assert auto == outputs.build_cues(r, resegment=False)  # ja auto -> raw
    assert forced != auto                                  # forcing on overrides


def test_romaji_cues_for_ja_strips_japanese_script():
    pytest.importorskip("cutlet")
    import re

    cues = outputs.romaji_cues(_ja_result_with_chars())
    assert cues, "expected romaji cues for ja"
    txt = " ".join(ln for c in cues for ln in c["lines"])
    assert txt.strip()
    assert re.search(r"[぀-ヿ㐀-鿿]", txt) is None  # no hiragana/katakana/kanji


def test_romaji_cues_empty_for_non_ja(sample_result):
    # en is not romanizable -> [] regardless of cutlet
    assert outputs.romaji_cues(sample_result) == []


def test_romaji_cues_empty_for_no_segments():
    pytest.importorskip("cutlet")
    assert outputs.romaji_cues({"language": "ja", "segments": []}) == []

