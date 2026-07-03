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


def test_resolve_resegment_auto_when_neither_flag():
    assert cli.resolve_resegment(False, False) is None


def test_resolve_resegment_raw_segments_overrides_force_on():
    # both set -> raw_segments wins (False)
    assert cli.resolve_resegment(True, True) is False


def test_resolve_resegment_force_on():
    assert cli.resolve_resegment(False, True) is True


def test_resolve_resegment_raw_segments_off():
    assert cli.resolve_resegment(True, False) is False


def test_resolve_romaji_auto():
    assert cli.resolve_romaji(False, False) is None


def test_resolve_romaji_no_romaji_wins():
    assert cli.resolve_romaji(True, True) is False


def test_resolve_romaji_force_on():
    assert cli.resolve_romaji(False, True) is True


def test_parser_parses_resegment_and_romaji_flags():
    ns = cli.build_parser().parse_args(["x.wav", "--resegment", "--romaji"])
    assert ns.resegment is True
    assert ns.romaji is True
    assert ns.raw_segments is False
    assert ns.no_romaji is False


def test_parser_parses_no_romaji():
    ns = cli.build_parser().parse_args(["x.wav", "--no-romaji"])
    assert ns.no_romaji is True
    assert ns.romaji is False


def test_parser_romaji_flags_mutually_exclusive():
    import pytest
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["x.wav", "--romaji", "--no-romaji"])
