"""
Registry of open-source ASR backends selectable from the overlay settings.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from asr_utils import warmup_speech_backend

log = logging.getLogger("vitt-overlay-server.asr.registry")

DEFAULT_ASR_MODEL_ID = "faster-whisper-base"

# Removed or renamed registry ids → current id (logged once per lookup).
_LEGACY_ASR_MODEL_ALIASES: dict[str, str] = {
}


class ASRBackend(Protocol):
    model_id: str

    def transcribe(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> str: ...


@dataclass(frozen=True)
class ASRModelInfo:
    id: str
    label: str
    description: str
    factory: Callable[[], ASRBackend]


def _build_registry() -> dict[str, ASRModelInfo]:
    from asr_faster_whisper import (
        create_base,
        create_base_translate_en,
        create_large,
        create_large_translate_en,
        create_medium,
        create_medium_translate_en,
        create_small,
        create_small_translate_en,
    )
    from asr_hinglish_equal import create as create_equal
    from asr_hinglish_oriserve import create_apex, create_swift
    from asr_hinglish_shunya import create as create_shunya
    from asr_hinglish_srota import create as create_srota
    from asr_indic_conformer import (
        create as create_conformer,
        create_en as create_conformer_en,
        create_hi as create_conformer_hi,
        create_ka as create_conformer_ka,
        create_mr as create_conformer_mr,
    )
    from asr_indic_whisper import create as create_indic_whisper

    entries = [
        ASRModelInfo(
            "faster-whisper-base",
            "Whisper Base (fast)",
            "General-purpose OpenAI Whisper via faster-whisper. Good default.",
            create_base,
        ),
        ASRModelInfo(
            "faster-whisper-small",
            "Whisper Small",
            "Better accuracy than base; slower, still multilingual.",
            create_small,
        ),
        ASRModelInfo(
            "faster-whisper-medium",
            "Whisper Medium",
            "Higher accuracy than small; slowest faster-whisper option on CPU.",
            create_medium,
        ),
        ASRModelInfo(
            "faster-whisper-large",
            "Whisper Large v3",
            "Best general Whisper accuracy; ~3 GB download, slow on CPU.",
            create_large,
        ),
        ASRModelInfo(
            "faster-whisper-base-translate-en",
            "Whisper Base → English",
            "Translate speech from any language into English (auto-detect source).",
            create_base_translate_en,
        ),
        ASRModelInfo(
            "faster-whisper-small-translate-en",
            "Whisper Small → English",
            "Translate to English; better quality than base translate.",
            create_small_translate_en,
        ),
        ASRModelInfo(
            "faster-whisper-medium-translate-en",
            "Whisper Medium → English",
            "Translate to English; recommended balance of speed and quality.",
            create_medium_translate_en,
        ),
        ASRModelInfo(
            "faster-whisper-large-translate-en",
            "Whisper Large → English",
            "Best translate-to-English quality; slow on CPU.",
            create_large_translate_en,
        ),
        ASRModelInfo(
            "indic-whisper",
            "IndicWhisper",
            "AI4Bharat Whisper fine-tune for Hindi and Indian languages.",
            create_indic_whisper,
        ),
        ASRModelInfo(
            "indic-conformer-hi",
            "IndicConformer — Hindi",
            "Transcribe Hindi speech (Devanagari). Language code: hi.",
            create_conformer_hi,
        ),
        ASRModelInfo(
            "indic-conformer-mr",
            "IndicConformer — Marathi",
            "Transcribe Marathi speech. Language code: mr.",
            create_conformer_mr,
        ),
        ASRModelInfo(
            "indic-conformer-ka",
            "IndicConformer — Kannada",
            "Transcribe Kannada speech. Uses model code kn.",
            create_conformer_ka,
        ),
        ASRModelInfo(
            "indic-conformer-en",
            "IndicConformer — English",
            "Code-switched English/Hindi transcription using IndicConformer.",
            create_conformer_en,
        ),
        ASRModelInfo(
            "indic-conformer",
            "IndicConformer (Hindi)",
            "Legacy alias for IndicConformer — Hindi. Indian languages only; use Whisper for English.",
            create_conformer,
        ),
        ASRModelInfo(
            "hinglish-oriserve-swift",
            "Hinglish — Oriserve Swift",
            "Fast Roman Hinglish; tuned for noisy Indian calls.",
            create_swift,
        ),
        ASRModelInfo(
            "hinglish-oriserve-apex",
            "Hinglish — Oriserve Apex",
            "Accurate Roman Hinglish for Hindi+English mix.",
            create_apex,
        ),
        ASRModelInfo(
            "hinglish-shunya",
            "Hinglish — Shunya",
            "Code-mixed output: Hindi in Devanagari, English in Latin.",
            create_shunya,
        ),
        ASRModelInfo(
            "hinglish-equal",
            "Hinglish — Equal AI",
            "Roman Hinglish conversational transcription.",
            create_equal,
        ),
        ASRModelInfo(
            "hinglish-srota",
            "Hinglish — Srota (Qwen3)",
            "Mixed-script Hinglish: Devanagari + Latin.",
            create_srota,
        ),
    ]
    return {item.id: item for item in entries}


ASR_MODELS: dict[str, ASRModelInfo] = _build_registry()

_instances: dict[str, ASRBackend] = {}
_warmed: set[str] = set()
_load_lock = threading.Lock()


def is_model_warmed(model_id: str | None) -> bool:
    return normalize_asr_model_id(model_id) in _warmed


def list_asr_models() -> list[dict[str, str]]:
    return [
        {"id": m.id, "label": m.label, "description": m.description}
        for m in ASR_MODELS.values()
    ]


def normalize_asr_model_id(model_id: str | None) -> str:
    if model_id and model_id in ASR_MODELS:
        return model_id
    if model_id and model_id in _LEGACY_ASR_MODEL_ALIASES:
        mapped = _LEGACY_ASR_MODEL_ALIASES[model_id]
        log.warning(
            "ASR model %r is no longer available; using %s instead",
            model_id,
            mapped,
        )
        return mapped
    if model_id and model_id not in ASR_MODELS:
        log.warning("Unknown ASR model %r; using default %s", model_id, DEFAULT_ASR_MODEL_ID)
    return DEFAULT_ASR_MODEL_ID


def get_asr_model_label(model_id: str | None) -> str:
    resolved = normalize_asr_model_id(model_id)
    info = ASR_MODELS.get(resolved)
    return info.label if info else resolved


def _create_instance(resolved: str) -> ASRBackend:
    info = ASR_MODELS[resolved]
    log.info("Initializing ASR backend: %s (%s)", info.label, resolved)
    return info.factory()


def get_transcriber(model_id: str | None = None) -> ASRBackend:
    resolved = normalize_asr_model_id(model_id)

    if resolved not in _instances:
        with _load_lock:
            if resolved not in _instances:
                _instances[resolved] = _create_instance(resolved)

    return _instances[resolved]


def ensure_model_warmed(model_id: str | None) -> None:
    """Download/load weights for lazy backends (HF models, etc.)."""
    resolved = normalize_asr_model_id(model_id)
    if resolved in _warmed:
        return

    with _load_lock:
        if resolved in _warmed:
            return

        info = ASR_MODELS[resolved]
        log.info("Warming ASR model: %s (%s)", info.label, resolved)

        if resolved not in _instances:
            _instances[resolved] = _create_instance(resolved)
        backend = _instances[resolved]

        warmup = getattr(backend, "warmup", None)
        if callable(warmup):
            warmup()
        elif hasattr(backend, "_ensure_loaded"):
            backend._ensure_loaded()
            # pipeline()/from_pretrained may return before weights finish downloading.
            warmup_speech_backend(backend)

        _warmed.add(resolved)
        log.info("ASR model ready: %s (%s)", info.label, resolved)
