"""
Registry of language-identification backends selectable from overlay settings.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from lid_utils import LIDResult

log = logging.getLogger("vitt-overlay-server.lid.registry")

DEFAULT_LID_MODEL_ID = "off"


class LIDBackend(Protocol):
    model_id: str

    def detect(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> LIDResult: ...


@dataclass(frozen=True)
class LIDModelInfo:
    id: str
    label: str
    description: str
    factory: Callable[[], LIDBackend] | None = None


def _build_registry() -> dict[str, LIDModelInfo]:
    from lid_codeswitch_lora import create as create_codeswitch_lora
    from lid_indic_superb import create as create_indic_superb
    from lid_mms import create as create_mms
    from lid_nemo import create_matchboxnet, create_titanet
    from lid_speechbrain_ecapa import create as create_speechbrain
    from lid_vaani import create as create_vaani
    from lid_vakgyata import create as create_vakgyata
    from lid_voxlect import create as create_voxlect

    entries = [
        LIDModelInfo(
            "off",
            "Off",
            "Language detection disabled.",
            None,
        ),
        LIDModelInfo(
            "speechbrain-ecapa-voxlingua107",
            "SpeechBrain ECAPA (VoxLingua107)",
            "ECAPA-TDNN on VoxLingua107 — 107 languages, with confidence scores.",
            create_speechbrain,
        ),
        LIDModelInfo(
            "meta-mms-lid",
            "Meta MMS-LID",
            "Facebook MMS Wav2Vec2 LID (default: 126 languages). Set MMS_LID_MODEL for larger variants.",
            create_mms,
        ),
        LIDModelInfo(
            "indic-superb-lid",
            "IndicSUPERB LID (12 Indian langs)",
            "12-language Indian speech LID aligned with IndicSUPERB/Kathbath (Vakgyata Wav2Vec2).",
            create_indic_superb,
        ),
        LIDModelInfo(
            "vakgyata-lid",
            "Vakgyata LID",
            "OneCXI open-vakgyata Wav2Vec2 — Indian speech LID (set VAKGYATA_LID_MODEL for variants).",
            create_vakgyata,
        ),
        LIDModelInfo(
            "codeswitch-lora-lid",
            "Code-Switched LoRA LID",
            "Whisper-large-v3 + LoRA on IndicVoices — 22 Indic langs + Indian English.",
            create_codeswitch_lora,
        ),
        LIDModelInfo(
            "voxlect-indic-lid",
            "Voxlect Indic LID",
            "Voxlect Whisper-small + LoRA — 22 Indic langs + Indian English.",
            create_voxlect,
        ),
        LIDModelInfo(
            "vaani-lid-v0",
            "Vaani-LID v0",
            "ARTPARK-IISc Vaani-LID — Whisper-turbo encoder, 42 Indic languages/dialects.",
            create_vaani,
        ),
        LIDModelInfo(
            "nemo-langid-titanet",
            "NeMo TitaNet-LID (AmberNet)",
            "NVIDIA NeMo langid_ambernet — compact TitaNet encoder on VoxLingua107.",
            create_titanet,
        ),
        LIDModelInfo(
            "nemo-langid-matchboxnet",
            "NeMo MatchboxNet LangID",
            "NeMo LangID via EncDecSpeakerLabelModel (set NEMO_LANGID_MATCHBOXNET_MODEL if using a custom checkpoint).",
            create_matchboxnet,
        ),
    ]
    return {item.id: item for item in entries}


LID_MODELS: dict[str, LIDModelInfo] = _build_registry()

_instances: dict[str, LIDBackend] = {}
_warmed: set[str] = set()
_load_lock = threading.Lock()


def is_lid_enabled(model_id: str | None) -> bool:
    resolved = normalize_lid_model_id(model_id)
    return resolved != "off"


def is_lid_model_warmed(model_id: str | None) -> bool:
    resolved = normalize_lid_model_id(model_id)
    if resolved == "off":
        return True
    return resolved in _warmed


def list_lid_models() -> list[dict[str, str]]:
    return [
        {"id": m.id, "label": m.label, "description": m.description}
        for m in LID_MODELS.values()
    ]


def normalize_lid_model_id(model_id: str | None) -> str:
    if model_id and model_id in LID_MODELS:
        return model_id
    if model_id and model_id not in LID_MODELS:
        log.warning("Unknown LID model %r; using %s", model_id, DEFAULT_LID_MODEL_ID)
    return DEFAULT_LID_MODEL_ID


def get_lid_model_label(model_id: str | None) -> str:
    resolved = normalize_lid_model_id(model_id)
    info = LID_MODELS.get(resolved)
    return info.label if info else resolved


def _create_instance(resolved: str) -> LIDBackend:
    info = LID_MODELS[resolved]
    if info.factory is None:
        raise ValueError(f"LID model {resolved!r} has no backend factory")
    log.info("Initializing LID backend: %s (%s)", info.label, resolved)
    return info.factory()


def get_lid_detector(model_id: str | None = None) -> LIDBackend | None:
    resolved = normalize_lid_model_id(model_id)
    if resolved == "off":
        return None

    if resolved not in _instances:
        with _load_lock:
            if resolved not in _instances:
                _instances[resolved] = _create_instance(resolved)

    return _instances[resolved]


def ensure_lid_model_warmed(model_id: str | None) -> None:
    resolved = normalize_lid_model_id(model_id)
    if resolved == "off" or resolved in _warmed:
        return

    with _load_lock:
        if resolved in _warmed:
            return

        info = LID_MODELS[resolved]
        log.info("Warming LID model: %s (%s)", info.label, resolved)

        if resolved not in _instances:
            _instances[resolved] = _create_instance(resolved)
        backend = _instances[resolved]

        warmup = getattr(backend, "warmup", None)
        if callable(warmup):
            warmup()

        _warmed.add(resolved)
        log.info("LID model ready: %s (%s)", info.label, resolved)
