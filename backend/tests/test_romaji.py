import pytest

from whisperx_project import romaji


def test_spaceless_languages_contains_ja_zh():
    assert "ja" in romaji.SPACELESS_LANGUAGES
    assert "zh" in romaji.SPACELESS_LANGUAGES


def test_romaji_languages_is_ja_only():
    assert romaji.ROMAJI_LANGUAGES == frozenset({"ja"})


def test_romaji_unavailable_is_runtime_error():
    assert issubclass(romaji.RomajiUnavailable, RuntimeError)


def test_is_cutlet_available_true_when_installed():
    pytest.importorskip("cutlet")
    # cutlet is installed in this venv (Task 1 installed it).
    assert romaji.is_cutlet_available() is True


def test_cutlet_foreign_spelling_enabled():
    pytest.importorskip("cutlet")
    assert romaji._cutlet().use_foreign_spelling is True


def test_cutlet_raises_when_unavailable(monkeypatch):
    import builtins

    import whisperx_project.romaji as R

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "cutlet":
            raise ImportError("simulated: cutlet not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    monkeypatch.setattr(R, "_CUTLET", None)  # reset the lazy singleton
    with pytest.raises(R.RomajiUnavailable):
        R._cutlet()  # now exercises the real `except ... raise ... from exc` branch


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


def test_romanize_result_raises_when_cutlet_unavailable(monkeypatch):
    import builtins

    import whisperx_project.romaji as R

    real_import = builtins.__import__

    def _fake_import(name, *args, **kwargs):
        if name == "cutlet":
            raise ImportError("simulated: cutlet not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)
    monkeypatch.setattr(R, "_CUTLET", None)
    with pytest.raises(R.RomajiUnavailable):
        R.romanize_result({"language": "ja", "segments": [{"start": 0.0, "end": 1.0, "text": "テスト", "words": []}]})
