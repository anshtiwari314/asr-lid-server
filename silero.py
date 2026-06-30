"""
Silero VAD model loader and per-frame speech probability.

Silero expects 512 samples @ 16 kHz (32 ms) per inference call.
The model is loaded once and shared across all WebSocket sessions.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

log = logging.getLogger("vitt-overlay-server.silero")

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512  # 32 ms @ 16 kHz

_model: Any = None
_load_lock = threading.Lock()


def get_silero_model(threshold: float = 0.5) -> "SileroVAD":
    """Return a shared Silero VAD wrapper (loads the torch hub model once)."""
    global _model
    if _model is None:
        with _load_lock:
            if _model is None:
                log.info("Loading Silero VAD model (first use may download weights)...")
                _model = SileroVAD(threshold=threshold)
                log.info("Silero VAD model ready")
    return _model


class SileroVAD:
    """Thin wrapper around the Silero VAD torch hub model."""

    def __init__(self, threshold: float = 0.5) -> None:
        import torch

        self.threshold = threshold
        self._torch = torch
        model, _utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
            onnx=False,
        )
        model.eval()
        self._model = model

    def speech_probability(self, pcm_frame: np.ndarray) -> float:
        """
        Return speech probability for one frame of PCM int16 audio.

        pcm_frame must contain exactly FRAME_SAMPLES (512) samples @ 16 kHz.
        """
        if pcm_frame.shape[0] != FRAME_SAMPLES:
            raise ValueError(
                f"Silero expects {FRAME_SAMPLES} samples, got {pcm_frame.shape[0]}"
            )

        audio = pcm_frame.astype(np.float32) / 32768.0
        tensor = self._torch.from_numpy(audio)

        with self._torch.no_grad():
            prob = self._model(tensor, SAMPLE_RATE).item()

        return float(prob)

    def is_speech(self, pcm_frame: np.ndarray) -> bool:
        return self.speech_probability(pcm_frame) >= self.threshold
