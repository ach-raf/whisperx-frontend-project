import pytest

from whisperx_project import cli


def test_parser_parses_flags():
    ns = cli.build_parser().parse_args(
        ["clip.wav", "--model", "large-v3", "--language", "en", "--no-diarize", "--batch-size", "8"]
    )
    assert ns.audio == "clip.wav"
    assert ns.model == "large-v3"
    assert ns.language == "en"
    assert ns.no_diarize is True
    assert ns.batch_size == 8


def test_parser_rejects_unknown_model():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["clip.wav", "--model", "bogus"])


def test_prompt_language_default_auto(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")
    assert cli.prompt_language() == "auto"


def test_prompt_language_code_lowercased(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "EN")
    assert cli.prompt_language() == "en"


def test_prompt_model_default(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "")
    assert cli.prompt_model() == "large-v3"


def test_prompt_model_pick(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda *a, **k: "1")
    assert cli.prompt_model() == "tiny"
