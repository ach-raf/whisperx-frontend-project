"""End-to-end checks of the FastAPI romaji/wrap wiring (the React app's path).

Injects a synthetic completed job into the manager and exercises the real
routes — no model, no GPU, no audio file. cutlet-driven tests skip if the
romaji extra isn't installed.
"""
import re

import pytest


def _ja_result():
    return {
        "language": "ja",
        "duration": 1.0,
        "diarized": False,
        "model": "large-v3",
        "segments": [{
            "id": 0, "start": 0.0, "end": 1.0, "text": "こんにちは", "speaker": None,
            "words": [{"word": c, "start": i * 0.1, "end": i * 0.1 + 0.1} for i, c in enumerate("こんにちは")],
        }],
    }


def _make_job(jid, result, settings=None):
    from whisperx_project.jobs import JOBS_DIR, Job

    return Job(
        id=jid,
        audio_path=JOBS_DIR / f"{jid}.wav",
        original_name=f"{jid}.wav",
        settings=settings or {"max_chars_per_line": 42, "max_lines": 2, "max_duration": 7.0, "romaji": None},
        status="done",
        stage="done",
        result=result,
    )


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from whisperx_project import api
    return TestClient(api.app)


CJK = re.compile(r"[぀-ヿ㐀-鿿]")


def test_transcript_returns_romaji_cues_for_ja(client):
    pytest.importorskip("cutlet")
    from whisperx_project.jobs import manager

    jid = "t_romaji_cues"
    manager._jobs[jid] = _make_job(jid, _ja_result())
    try:
        r = client.get(f"/api/jobs/{jid}/transcript")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["romaji_cues"], "expected romaji cues for ja"
        txt = " ".join(ln for c in body["romaji_cues"] for ln in c["lines"])
        assert txt.strip()
        assert CJK.search(txt) is None  # no Japanese script in romaji
    finally:
        manager._jobs.pop(jid, None)


def test_download_romaji_srt_has_no_cjk(client):
    pytest.importorskip("cutlet")
    from whisperx_project.jobs import manager

    jid = "t_romaji_dl"
    manager._jobs[jid] = _make_job(jid, _ja_result())
    try:
        r = client.get(f"/api/jobs/{jid}/download", params={"fmt": "srt", "romaji": True})
        assert r.status_code == 200, r.text
        assert "こんにちは" not in r.text
        assert CJK.search(r.text) is None
        assert '.romaji.srt' in r.headers.get("content-disposition", "")
    finally:
        manager._jobs.pop(jid, None)


def test_download_srt_is_raw_japanese_for_ja(client):
    # No romaji flag: primary SRT for ja is raw (auto-skip wrap), Japanese intact.
    from whisperx_project.jobs import manager

    jid = "t_raw_ja"
    manager._jobs[jid] = _make_job(jid, _ja_result())
    try:
        r = client.get(f"/api/jobs/{jid}/download", params={"fmt": "srt"})
        assert r.status_code == 200, r.text
        assert "こんにちは" in r.text
    finally:
        manager._jobs.pop(jid, None)


def test_download_romaji_409_when_cutlet_missing(client, monkeypatch):
    # If cutlet is absent, the romaji download returns 409 (not a 500 crash).
    from whisperx_project import api
    from whisperx_project.jobs import manager

    monkeypatch.setattr(api, "is_cutlet_available", lambda: False)
    jid = "t_no_cutlet"
    manager._jobs[jid] = _make_job(jid, _ja_result())
    try:
        r = client.get(f"/api/jobs/{jid}/download", params={"fmt": "srt", "romaji": True})
        assert r.status_code == 409
    finally:
        manager._jobs.pop(jid, None)
