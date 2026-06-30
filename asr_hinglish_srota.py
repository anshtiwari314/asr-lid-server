"""
Srota — Qwen3-ASR fine-tuned for Hinglish (mixed Devanagari + Latin script).

HF model: moorlee/qwen3-asr-0.6b-hinglish
Requires: pip install qwen-asr  (registers the qwen3_asr architecture)
Best for: natural code-mixed output like "मेरा favourite festival Diwali है".
"""

from __future__ import annotations

import logging

import numpy as np

from asr_utils import pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.asr.hinglish-srota")

HF_MODEL = "moorlee/qwen3-asr-0.6b-hinglish"


class SrotaHinglishASR:
    model_id = "hinglish-srota"

    def __init__(self) -> None:
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        import torch
        from qwen_asr import Qwen3ASRModel

        load_kwargs: dict = {"trust_remote_code": True}
        if torch.cuda.is_available():
            load_kwargs["dtype"] = torch.bfloat16
            load_kwargs["device_map"] = "cuda:0"
        else:
            load_kwargs["torch_dtype"] = torch.float32
            load_kwargs["device_map"] = "cpu"

        log.info("Loading Srota Hinglish model=%s device=%s", HF_MODEL, load_kwargs.get("device_map"))
        self._model = Qwen3ASRModel.from_pretrained(HF_MODEL, **load_kwargs)

    def transcribe(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> str:
        if pcm_int16.size == 0:
            return ""

        self._ensure_loaded()
        audio = pcm_int16_to_float32(pcm_int16)

        results = self._model.transcribe(
            audio=(audio, sample_rate),
            language=None,
        )
        return (results[0].text or "").strip()


def create() -> SrotaHinglishASR:
    return SrotaHinglishASR()
