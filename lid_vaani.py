"""
ARTPARK-IISc Vaani-LID_v0 — Indic spoken language classifier (42 languages).

HF model: ARTPARK-IISc/Vaani-LID_v0
Architecture: Whisper-large-v3-turbo encoder + pooled attention + linear head.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numpy as np
import torch

from lid_utils import LIDResult, parse_label_string, pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.lid.vaani")

HF_MODEL = os.getenv("VAANI_LID_MODEL", "ARTPARK-IISc/Vaani-LID_v0")

_shared_pipe: Any = None
_shared_lock = threading.Lock()


class VaaniLID:
    model_id = "vaani-lid-v0"

    def _ensure_loaded(self) -> Any:
        global _shared_pipe

        if _shared_pipe is not None:
            return _shared_pipe

        with _shared_lock:
            if _shared_pipe is not None:
                return _shared_pipe

            try:
                from transformers import pipeline
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "transformers is required for Vaani-LID. "
                    "Install with: ~/venv/bin/pip install transformers"
                ) from exc
            try:
                import pytorch_metric_learning  # noqa: F401
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "pytorch_metric_learning is required for Vaani-LID. "
                    "Install with: ~/venv/bin/pip install pytorch_metric_learning"
                ) from exc

            device = 0 if torch.cuda.is_available() else -1
            log.info("Loading Vaani-LID model=%s device=%s", HF_MODEL, device)
            _shared_pipe = pipeline(
                "audio-classification",
                model=HF_MODEL,
                trust_remote_code=True,
                device=device,
            )
            return _shared_pipe

    def warmup(self) -> None:
        silence = np.zeros(16_000, dtype=np.int16)
        self.detect(silence)

    def detect(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> LIDResult:
        if pcm_int16.size == 0:
            return LIDResult("", "unknown", 0.0)

        if sample_rate != 16_000:
            raise ValueError("Vaani-LID expects 16 kHz audio")

        pipe = self._ensure_loaded()
        audio = pcm_int16_to_float32(pcm_int16)
        results = pipe({"array": audio, "sampling_rate": sample_rate})

        if not results:
            return LIDResult("", "unknown", 0.0)

        top = results[0]
        label = str(top.get("label", ""))
        confidence = float(top.get("score", 0.0))
        code, name = parse_label_string(label)
        return LIDResult(language_code=code, language_name=name, confidence=confidence)


def create() -> VaaniLID:
    return VaaniLID()
