"""
AI4Bharat IndicConformer — Conformer ASR for 22 Indian languages.

HF model: ai4bharat/indic-conformer-600m-multilingual
Best for: Hindi/regional languages, lower hallucination than generative Whisper.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numpy as np
import torch

from asr_utils import pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.asr.indic-conformer")

HF_MODEL = os.getenv(
    "INDIC_CONFORMER_MODEL", "ai4bharat/indic-conformer-600m-multilingual"
)
DECODER = os.getenv("INDIC_CONFORMER_DECODER", "ctc")

# From ai4bharat/indic-conformer-600m-multilingual language_masks.json — no English.
SUPPORTED_LANGUAGE_CODES = frozenset(
    {
        "as",
        "bn",
        "brx",
        "doi",
        "gu",
        "hi",
        "kn",
        "kok",
        "ks",
        "mai",
        "ml",
        "mni",
        "mr",
        "ne",
        "or",
        "pa",
        "sa",
        "sat",
        "sd",
        "ta",
        "te",
        "ur",
    }
)

_shared_model: Any = None
_shared_model_lock = threading.Lock()


class IndicConformerASR:
    def __init__(self, language_code: str, registry_id: str) -> None:
        if language_code not in SUPPORTED_LANGUAGE_CODES:
            supported = ", ".join(sorted(SUPPORTED_LANGUAGE_CODES))
            raise ValueError(
                f"IndicConformer does not support language {language_code!r}. "
                f"Supported codes: {supported}. Use Whisper for English."
            )
        self.language_code = language_code
        self.model_id = registry_id
        self._model = None

    def _ensure_loaded(self) -> None:
        global _shared_model

        if _shared_model is not None:
            self._model = _shared_model
            return

        with _shared_model_lock:
            if _shared_model is not None:
                self._model = _shared_model
                return

            from transformers import AutoModel

            log.info("Loading IndicConformer HF model=%s", HF_MODEL)
            try:
                _shared_model = AutoModel.from_pretrained(HF_MODEL, trust_remote_code=True)
            except OSError as exc:
                if "gated repo" in str(exc).lower():
                    raise OSError(
                        f"IndicConformer ({HF_MODEL}) is a gated Hugging Face model. "
                        "Accept the license on the model page, then run: "
                        "huggingface-cli login (or set HF_TOKEN). "
                        f"Details: {exc}"
                    ) from exc
                raise
            _shared_model.eval()
            self._model = _shared_model

    def transcribe(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> str:
        if pcm_int16.size == 0:
            return ""

        if sample_rate != 16_000:
            raise ValueError("IndicConformer expects 16 kHz audio")

        self._ensure_loaded()
        audio = pcm_int16_to_float32(pcm_int16)
        wav = torch.from_numpy(audio).unsqueeze(0)

        with torch.inference_mode():
            text = self._model(wav, self.language_code, DECODER)

        if isinstance(text, (list, tuple)):
            text = text[0]
        return str(text).strip()


def create_hi() -> IndicConformerASR:
    return IndicConformerASR("hi", "indic-conformer-hi")


def create_mr() -> IndicConformerASR:
    return IndicConformerASR("mr", "indic-conformer-mr")


def create_ka() -> IndicConformerASR:
    # Overlay id uses "ka"; IndicConformer expects ISO code "kn" for Kannada.
    return IndicConformerASR("kn", "indic-conformer-ka")


def create_en() -> IndicConformerASR:
    """
    Indic-Conformer doesn't have an 'en' mask. It is designed to handle English 
    code-switching within regional languages natively. We use 'hi' to enable 
    code-switched Hinglish transcription.
    """
    return IndicConformerASR("hi", "indic-conformer-en")


def create() -> IndicConformerASR:
    """Legacy registry id `indic-conformer` → Hindi."""
    return create_hi()
