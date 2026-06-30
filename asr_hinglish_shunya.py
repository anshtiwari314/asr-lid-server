"""
Shunya Labs zero-stt-hinglish — code-mixed Hindi+English (mixed script output).

HF model: shunyalabs/zero-stt-hinglish
Best for: conversational Hinglish with English words in Latin script.
"""

from __future__ import annotations

import logging

import numpy as np

from asr_utils import pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.asr.hinglish-shunya")

HF_MODEL = "shunyalabs/zero-stt-hinglish"


class ShunyaHinglishASR:
    model_id = "hinglish-shunya"

    def __init__(self) -> None:
        self._pipe = None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return

        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        log.info("Loading Shunya Hinglish model=%s", HF_MODEL)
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
        result = self._pipe({"array": audio, "sampling_rate": sample_rate})
        return (result.get("text") or "").strip()


def create() -> ShunyaHinglishASR:
    return ShunyaHinglishASR()
