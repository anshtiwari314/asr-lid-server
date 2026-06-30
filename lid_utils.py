"""Shared helpers for language-identification backends."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# ISO 639-1 / common codes → display name (lowercase).
LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    "hi": "hindi",
    "en": "english",
    "mr": "marathi",
    "kn": "kannada",
    "ta": "tamil",
    "te": "telugu",
    "bn": "bengali",
    "gu": "gujarati",
    "pa": "punjabi",
    "ur": "urdu",
    "ml": "malayalam",
    "or": "odia",
    "as": "assamese",
    "ne": "nepali",
    "si": "sinhala",
    "sa": "sanskrit",
    "kok": "konkani",
    "ks": "kashmiri",
    "sd": "sindhi",
    "doi": "dogri",
    "mai": "maithili",
    "mni": "manipuri",
    "brx": "bodo",
    "sat": "santali",
}

# ISO 639-3 (MMS-LID) → ISO 639-1-ish code used in the overlay.
ISO639_3_TO_CODE: dict[str, str] = {
    "hin": "hi",
    "eng": "en",
    "mar": "mr",
    "kan": "kn",
    "tam": "ta",
    "tel": "te",
    "ben": "bn",
    "guj": "gu",
    "pan": "pa",
    "urd": "ur",
    "mal": "ml",
    "ori": "or",
    "asm": "as",
    "nep": "ne",
    "sin": "si",
    "san": "sa",
    "kok": "kok",
    "kas": "ks",
    "snd": "sd",
    "doi": "doi",
    "mai": "mai",
    "mni": "mni",
    "brx": "brx",
    "sat": "sat",
    "fra": "fr",
    "deu": "de",
    "spa": "es",
    "por": "pt",
    "rus": "ru",
    "jpn": "ja",
    "kor": "ko",
    "cmn": "zh",
    "arb": "ar",
}


@dataclass(frozen=True)
class LIDResult:
    language_code: str
    language_name: str
    confidence: float


def pcm_int16_to_float32(pcm_int16: np.ndarray) -> np.ndarray:
    return pcm_int16.astype(np.float32) / 32768.0


def language_code_to_name(code: str) -> str:
    normalized = code.strip().lower().split("-")[0].split("_")[0]
    return LANGUAGE_DISPLAY_NAMES.get(normalized, normalized)


def parse_label_string(label: str) -> tuple[str, str]:
    """
    Parse labels like ``hi: Hindi``, ``Hindi``, or ``hi``.

    Returns (language_code, language_name).
    """
    text = label.strip()
    if not text:
        return "", "unknown"

    colon_match = re.match(r"^([a-zA-Z]{2,3})\s*:\s*(.+)$", text)
    if colon_match:
        code = colon_match.group(1).lower()
        name = colon_match.group(2).strip().lower()
        return code, name

    if len(text) <= 3 and text.isalpha():
        code = text.lower()
        return code, language_code_to_name(code)

    lowered = text.lower()
    for code, name in LANGUAGE_DISPLAY_NAMES.items():
        if name == lowered:
            return code, name

    # Dialect/regional names (e.g. Vaani-LID): use full slug as code.
    slug = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
    return slug or lowered, lowered


def format_lid_text(result: LIDResult) -> str:
    pct = round(result.confidence * 100, 1)
    return f"{result.language_name} ({pct}%)"


def normalize_hf_lid_label(label: str) -> tuple[str, str]:
    """
    Normalize Hugging Face LID labels such as ``hin``, ``hi-IN``, or ``Hindi``.
    """
    text = label.strip()
    if not text:
        return "", "unknown"

    if "-" in text and len(text.split("-")[0]) <= 3:
        code = text.split("-")[0].lower()
        return code, language_code_to_name(code)

    lowered = text.lower()
    if lowered in ISO639_3_TO_CODE:
        code = ISO639_3_TO_CODE[lowered]
        return code, language_code_to_name(code)

    if len(lowered) == 3 and lowered.isalpha():
        code = ISO639_3_TO_CODE.get(lowered, lowered)
        return code, language_code_to_name(code)

    if len(lowered) <= 3 and lowered.isalpha():
        return lowered, language_code_to_name(lowered)

    return lowered[:3] if len(lowered) >= 2 else lowered, lowered
