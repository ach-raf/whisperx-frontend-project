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
