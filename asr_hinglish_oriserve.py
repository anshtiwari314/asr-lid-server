"""
Oriserve Whisper-Hindi2Hinglish — Hinglish ASR for noisy Indian environments.

Models:
  - Oriserve/Whisper-Hindi2Hinglish-Swift  (fast)
  - Oriserve/Whisper-Hindi2Hinglish-Apex     (accurate)
Output: Roman Hinglish text.
"""

from __future__ import annotations

import logging

import numpy as np

from asr_utils import pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.asr.hinglish-oriserve")


class OriserveHinglishASR:
    def __init__(self, model_id: str, hf_model: str) -> None:
        self.model_id = model_id
        self.hf_model = hf_model
        self._pipe = None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return

        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        log.info("Loading Oriserve Hinglish model=%s", self.hf_model)
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=self.hf_model,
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


def create_swift() -> OriserveHinglishASR:
    return OriserveHinglishASR(
        "hinglish-oriserve-swift",
        "Oriserve/Whisper-Hindi2Hinglish-Swift",
    )


def create_apex() -> OriserveHinglishASR:
    return OriserveHinglishASR(
        "hinglish-oriserve-apex",
        "Oriserve/Whisper-Hindi2Hinglish-Apex",
    )
