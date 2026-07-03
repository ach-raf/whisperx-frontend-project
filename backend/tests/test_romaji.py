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
