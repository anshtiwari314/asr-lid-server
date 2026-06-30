"""
Equal AI whisper-transliterate — native Hinglish conversational output.

HF model: equal-ai/whisper-transliterate
Output: Roman Hinglish (use language=en in generate_kwargs per model docs).
"""

from __future__ import annotations

import logging

import numpy as np

from asr_utils import pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.asr.hinglish-equal")

HF_MODEL = "equal-ai/whisper-transliterate"


class EqualHinglishASR:
    model_id = "hinglish-equal"

    def __init__(self) -> None:
        self._pipe = None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return

        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        log.info("Loading Equal AI Hinglish model=%s", HF_MODEL)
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
            generate_kwargs={"task": "transcribe", "language": "en"},
        )
        return (result.get("text") or "").strip()


def create() -> EqualHinglishASR:
    return EqualHinglishASR()
