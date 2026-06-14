import json

import pytest

from whisperx_project import outputs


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
