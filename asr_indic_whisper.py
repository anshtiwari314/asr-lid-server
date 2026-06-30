"""
AI4Bharat IndicWhisper (Hugging Face Whisper fine-tune for Indian languages).

HF model: parthiv11/indic_whisper_hi_multi_gpu
Best for: Hindi and Indian-accent speech (monolingual-first).
"""

from __future__ import annotations

import logging
import os

import numpy as np

from asr_utils import pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.asr.indic-whisper")

HF_MODEL = os.getenv("INDIC_WHISPER_MODEL", "parthiv11/indic_whisper_hi_multi_gpu")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "hi")


class IndicWhisperASR:
    model_id = "indic-whisper"

    def __init__(self) -> None:
        self._pipe = None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return

        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        log.info("Loading IndicWhisper HF model=%s device=%s", HF_MODEL, device)
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=HF_MODEL,
            device=device,
            torch_dtype=dtype,
        )

    def transcribe(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> str:
        if pcm_int16.size == 0:
            return ""

        self._ensure_loaded()
        audio = pcm_int16_to_float32(pcm_int16)

        result = self._pipe(
            {"array": audio, "sampling_rate": sample_rate},
            generate_kwargs={"task": "transcribe", "language": WHISPER_LANGUAGE},
        )
        return (result.get("text") or "").strip()


def create() -> IndicWhisperASR:
    return IndicWhisperASR()
