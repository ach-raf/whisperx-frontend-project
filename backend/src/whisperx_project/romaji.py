"""Japanese -> romaji via cutlet (MeCab/fugashi). Optional, lazily loaded.

No `whisperx` import here; this module is pure and unit-testable. cutlet is
imported only inside `_cutlet()`, so importing this module never requires it.
"""
from __future__ import annotations

from typing import Any

# Languages whose script has no word spaces, so the Latin-style re-segmentation
# logic (English conjunctions, ".!?" sentence ends) does not apply. Mirrors
# whisperx.alignment.LANGUAGES_WITHOUT_SPACES; defined locally to stay whisperx-free.
SPACELESS_LANGUAGES = frozenset({"ja", "zh"})

# Languages we can romanize (Japanese only for now).
ROMAJI_LANGUAGES = frozenset({"ja"})


class RomajiUnavailable(RuntimeError):
    """Raised when romaji output was requested but cutlet is not installed."""


def is_cutlet_available() -> bool:
    """True iff cutlet + fugashi import cleanly (dictionary still may need downloading)."""
    try:
        import cutlet  # noqa: F401
        import fugashi  # noqa: F401
    except Exception:
        return False
    return True


_CUTLET: Any = None


def _cutlet():
    """Return a process-wide Cutlet (Modified Hepburn, foreign spelling on).

    Raises RomajiUnavailable if cutlet is not installed.
    """
    global _CUTLET
    if _CUTLET is None:
        try:
            import cutlet
        except Exception as exc:  # pragma: no cover - exercised via monkeypatch
            raise RomajiUnavailable(
                "cutlet is not installed. Install the 'romaji' extra: "
                "pip install cutlet fugashi unidic && python -m unidic download"
            ) from exc
        katsu = cutlet.Cutlet()           # Modified Hepburn by default
        katsu.use_foreign_spelling = True  # render recognized English loanwords in English
        _CUTLET = katsu
    return _CUTLET
