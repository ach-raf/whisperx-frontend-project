"""TranscriptionEngine: the whisperx pipeline. Only this module imports whisperx."""
from __future__ import annotations

import warnings
from pathlib import Path

# torchcodec has no Windows build, so importing whisperx triggers pyannote's
# "torchcodec is not installed correctly" UserWarning. whisperx/torch reset
# warning filters on import, so config-level filters get wiped — suppress inside
# a catch_warnings scoped to the import itself.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import whisperx

from . import config, models, outputs


class TranscriptionEngine:
    """Load an ASR model once, transcribe many files.

    Takes plain Python types; returns a plain dict. Knows nothing about the
    CLI or Streamlit.
    """

    def __init__(
        self,
        model: str = models.DEFAULT_MODEL,
        *,
        device: str | None = None,
        compute_type: str | None = None,
        language: str | None = None,
        diarize: bool = True,
        align: bool = True,
        batch_size: int = 16,
        hf_token: str | None = None,
    ):
        models.get_model(model)  # validate up front
        self.model_key = model
        self.device = device or config.detect_device("cuda")
        self.compute_type = compute_type or config.default_compute_type(self.device)
        self.language = None if language in (None, "", "auto") else language
        self.diarize = diarize
        self.align = align
        self.batch_size = batch_size
        self.hf_token = hf_token if hf_token is not None else config.load_hf_token()

        if self.diarize and not self.hf_token:
            raise RuntimeError(
                "Diarization requires an HF token. Set hf_token_read_only in .env, "
                "pass hf_token=..., or construct with diarize=False."
            )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Pass `language` so whisperx pre-builds the tokenizer at load time.
            # Without it, load_model logs "No language specified, language will
            # be detected for each audio file" even when the user picked one —
            # the language was only being honored at transcribe() time. When
            # self.language is None (auto-detect) this matches the old behavior.
            self._asr = whisperx.load_model(
                self.model_key,
                self.device,
                compute_type=self.compute_type,
                download_root=str(config.MODELS_ASR),
                language=self.language,
            )
        self._align_model = None
        self._align_meta = None

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        on_stage=None,
    ) -> dict:
        def _emit(stage: str) -> None:
            if on_stage is not None:
                try:
                    on_stage(stage)
                except Exception:
                    pass  # progress reporting must never break transcription

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audio = whisperx.load_audio(str(audio_path))
            _emit("transcribing")
            result = self._asr.transcribe(
                audio, batch_size=self.batch_size, language=self.language
            )
            language = result.get("language", self.language or "unknown")

            if self.align:
                _emit("aligning")
                self._maybe_load_align(language)
                if self._align_model is not None:
                    result = whisperx.align(
                        result["segments"],
                        self._align_model,
                        self._align_meta,
                        audio,
                        self.device,
                        return_char_alignments=False,
                    )
                    result["language"] = language

            if self.diarize:
                _emit("diarizing")
                from whisperx.diarize import DiarizationPipeline

                diarize_pipeline = DiarizationPipeline(token=self.hf_token, device=self.device)
                diar_segments = diarize_pipeline(
                    audio, min_speakers=min_speakers, max_speakers=max_speakers
                )
                result = whisperx.assign_word_speakers(diar_segments, result)

        segments = self._normalize(result.get("segments", []))
        duration = max((s.get("end") or 0.0 for s in segments), default=0.0)

        return {
            "audio": str(audio_path),
            "language": language,
            "model": self.model_key,
            "diarized": self.diarize,
            "duration": round(float(duration), 3),
            "segments": segments,
        }

    def _maybe_load_align(self, language: str) -> None:
        if self._align_model is not None:
            return
        try:
            self._align_model, self._align_meta = whisperx.load_align_model(
                language_code=language, device=self.device
            )
        except Exception as exc:  # no default align model for this language
            self._align_model = None
            self._align_meta = None
            warnings.warn(
                f"Could not load alignment model for '{language}': {exc}. "
                "Skipping alignment (segment-level only)."
            )

    @staticmethod
    def _normalize(segments: list[dict]) -> list[dict]:
        out = []
        for index, seg in enumerate(segments):
            words = [
                {
                    "word": w.get("word", w.get("text", "")),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "score": w.get("score"),
                    "speaker": w.get("speaker"),
                }
                for w in (seg.get("words") or [])
            ]
            out.append(
                {
                    "id": seg.get("id", index),
                    "start": seg.get("start"),
                    "end": seg.get("end"),
                    "text": (seg.get("text") or "").strip(),
                    "speaker": seg.get("speaker"),
                    "confidence": outputs.segment_confidence(words),
                    "words": words,
                }
            )
        return out
