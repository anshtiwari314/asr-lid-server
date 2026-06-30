"""Shared helpers for open-source ASR backends."""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("vitt-overlay-server.asr.utils")

WARMUP_SAMPLES = 16_000  # 1 s @ 16 kHz


def pcm_int16_to_float32(pcm_int16: np.ndarray) -> np.ndarray:
    return pcm_int16.astype(np.float32) / 32768.0


def filter_faster_whisper_segments(segments) -> str:
    parts: list[str] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        if getattr(segment, "no_speech_prob", 0.0) > 0.85:
            continue
        if getattr(segment, "avg_logprob", 0.0) < -1.5:
            continue
        parts.append(text)
    return " ".join(parts).strip()


def warmup_speech_backend(transcriber: object) -> None:
    """
    Run a tiny inference so lazy HF downloads/loads finish before we report ready.

    transformers ``pipeline()`` can return before large ``model.safetensors`` shards
    are fully downloaded; a short transcribe forces the full load to complete.
    """
    silence = np.zeros(WARMUP_SAMPLES, dtype=np.int16)
    model_id = getattr(transcriber, "model_id", type(transcriber).__name__)
    log.info("Running ASR warmup inference for %s", model_id)
    transcriber.transcribe(silence)  # type: ignore[attr-defined]
    log.info("ASR warmup inference complete for %s", model_id)
