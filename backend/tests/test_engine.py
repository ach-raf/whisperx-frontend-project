"""Engine: language must reach whisperx.load_model.

Regression for the misleading "No language specified, language will be detected
for each audio file" log line that fired even when the user selected a language
in the UI. The language was being passed to transcribe() but not load_model().
"""
from whisperx_project import engine as engine_mod
from whisperx_project.engine import TranscriptionEngine


def _stub_load_model(monkeypatch, capture: dict) -> None:
    def fake_load_model(*args, **kwargs):
        capture["args"] = args
        capture["kwargs"] = kwargs
        return object()  # stand-in for the ASR pipeline; never called here

    # engine.py does `import whisperx` then `whisperx.load_model(...)`, so patch
    # the attribute on the module object the engine actually references.
    monkeypatch.setattr(engine_mod.whisperx, "load_model", fake_load_model)


def test_load_model_receives_selected_language(monkeypatch):
    captured: dict = {}
    _stub_load_model(monkeypatch, captured)

    TranscriptionEngine("large-v3", language="ja", diarize=False, align=False)

    assert captured["kwargs"].get("language") == "ja"


def test_load_model_language_none_for_auto(monkeypatch):
    # "auto" must pass through as None so genuine auto-detection (and its
    # informational log line) still works as before.
    captured: dict = {}
    _stub_load_model(monkeypatch, captured)

    TranscriptionEngine("large-v3", language="auto", diarize=False, align=False)

    assert captured["kwargs"].get("language") is None
