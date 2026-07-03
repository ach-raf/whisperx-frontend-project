"""Thin Streamlit test harness over TranscriptionEngine. Run:
    uv run streamlit run src/whisperx_project/ui.py
"""
from __future__ import annotations

import json
import tempfile

import streamlit as st

# Absolute imports: `streamlit run src/whisperx_project/ui.py` executes this
# file as a standalone script (no package context), so relative `from .` fails.
from whisperx_project import models, outputs
from whisperx_project.engine import TranscriptionEngine


def get_engine(settings: dict) -> TranscriptionEngine:
    cache_key = (
        settings["model"],
        settings["device"],
        settings["compute_type"],
        settings["diarize"],
        settings["align"],
        settings["language"],
    )
    engine = st.session_state.get("_engine")
    if engine is None or st.session_state.get("_engine_key") != cache_key:
        engine = TranscriptionEngine(
            model=settings["model"],
            device=settings["device"] or None,
            compute_type=settings["compute_type"] or None,
            language=settings["language"] or None,
            diarize=settings["diarize"],
            align=settings["align"],
        )
        st.session_state["_engine"] = engine
        st.session_state["_engine_key"] = cache_key
    return engine


def main():
    st.set_page_config(page_title="WhisperX", layout="centered")
    st.title("WhisperX Transcriber")

    with st.sidebar:
        st.header("Settings")
        model_keys = list(models.MODEL_REGISTRY)
        default_idx = model_keys.index(models.DEFAULT_MODEL)
        model = st.selectbox(
            "Model",
            model_keys,
            index=default_idx,
            format_func=lambda k: models.get_model(k).display
            + ("" if models.is_downloaded(k) else "  (needs download)"),
        )
        auto = st.checkbox("Auto-detect language", value=True)
        language = None
        if not auto:
            language = st.text_input("Language code (e.g. en, fr, de)", value="en")
        device = st.selectbox("Device", ["cuda", "cpu"], index=0)
        compute_type = st.selectbox("Compute type", ["float16", "int8", "float32"], index=0)
        diarize = st.checkbox("Speaker diarization", value=True)
        align = st.checkbox("Word alignment", value=True)
        resegment_mode = st.selectbox(
            "Re-segment subtitles", ["Auto", "On", "Off"], index=0,
            help="Auto = off for Japanese/Chinese (Latin logic does not apply).",
        )
        _resegment_map = {"Auto": None, "On": True, "Off": False}
        resegment = _resegment_map[resegment_mode]
        col_c, col_l = st.columns(2)
        with col_c:
            max_chars = st.number_input("Max chars/line", min_value=10, max_value=120, value=42)
        with col_l:
            max_lines = st.number_input("Max lines/cue", min_value=1, max_value=4, value=2)
        romaji = st.checkbox("Romaji subtitles (Japanese)", value=True)
        min_speakers = max_speakers = None
        if diarize:
            col1, col2 = st.columns(2)
            with col1:
                min_speakers = st.number_input("Min speakers", 0, 20, 0)
            with col2:
                max_speakers = st.number_input("Max speakers", 0, 20, 0)

    uploaded = st.file_uploader(
        "Audio/video file", type=["wav", "mp3", "m4a", "flac", "mp4", "mkv"]
    )

    if uploaded is not None and st.button("Transcribe", type="primary"):
        suffix = "." + uploaded.name.rsplit(".", 1)[-1]
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        settings = {
            "model": model,
            "device": device,
            "compute_type": compute_type,
            "diarize": diarize,
            "align": align,
            "language": language,
        }
        try:
            with st.spinner("Loading model + transcribing (first run downloads the model)..."):
                engine = get_engine(settings)
                result = engine.transcribe(
                    tmp_path,
                    min_speakers=min_speakers or None,
                    max_speakers=max_speakers or None,
                )
        except Exception as exc:
            st.error(f"Transcription failed: {exc}")
            return

        st.success(
            f"Done - language: {result['language']}, duration: {result['duration']}s, "
            f"{len(result['segments'])} segments"
        )

        srt_text = outputs.to_srt(
            result, resegment=resegment,
            max_chars_per_line=max_chars, max_lines=max_lines,
        )
        json_text = outputs.to_json(result)

        tabs = ["SRT", "JSON"]
        romaji_text = None
        if romaji and result.get("language") == "ja":
            from whisperx_project.romaji import is_cutlet_available, romanize_result
            if is_cutlet_available():
                romaji_text = outputs.to_srt(
                    romanize_result(result), resegment=True,
                    max_chars_per_line=max_chars, max_lines=max_lines,
                )
                tabs.append("Romaji")
            else:
                st.warning(
                    "Romaji requested but cutlet is not installed. "
                    "Run: pip install cutlet fugashi unidic && python -m unidic download"
                )
        tab_srt, tab_json, *rest = st.tabs(tabs)
        tab_romaji = rest[0] if rest else None

        with tab_srt:
            st.code(srt_text, language="text")
            st.download_button("Download SRT", srt_text, file_name="transcript.srt", mime="text/plain")
        with tab_json:
            st.json(json.loads(json_text))
            st.download_button(
                "Download JSON", json_text, file_name="transcript.json", mime="application/json"
            )
        if tab_romaji is not None and romaji_text is not None:
            with tab_romaji:
                st.code(romaji_text, language="text")
                st.download_button(
                    "Download Romaji SRT", romaji_text,
                    file_name="transcript.romaji.srt", mime="text/plain",
                )


if __name__ == "__main__":
    main()
