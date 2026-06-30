"""
OpenAI Whisper via faster-whisper (CTranslate2).

Supports transcribe (same language) and translate (any language → English).
"""

from __future__ import annotations

import logging
import os

import numpy as np

from asr_utils import filter_faster_whisper_segments, pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.asr.faster-whisper")

WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE") or None
WHISPER_CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", os.cpu_count() or 4))
WHISPER_NUM_WORKERS = int(os.getenv("WHISPER_NUM_WORKERS", "1"))


class FasterWhisperASR:
    model_id: str

    def __init__(self, model_size: str = "base", *, translate: bool = False) -> None:
        from faster_whisper import WhisperModel

        self._translate = translate
        if translate:
            self.model_id = f"faster-whisper-{model_size}-translate-en"
        else:
            self.model_id = f"faster-whisper-{model_size}"

        log.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s cpu_threads=%s num_workers=%s",
            model_size,
            WHISPER_DEVICE,
            WHISPER_COMPUTE_TYPE,
            WHISPER_CPU_THREADS,
            WHISPER_NUM_WORKERS,
        )
        self._model = WhisperModel(
            model_size,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
            cpu_threads=WHISPER_CPU_THREADS,
            num_workers=WHISPER_NUM_WORKERS,
        )

    def transcribe(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> str:
        if pcm_int16.size == 0:
            return ""

        audio = pcm_int16_to_float32(pcm_int16)

        task = "translate" if self._translate else "transcribe"
        # Translate auto-detects source language; transcribe uses optional WHISPER_LANGUAGE.
        language = None if self._translate else WHISPER_LANGUAGE

        segments, _info = self._model.transcribe(
            audio,
            task=task,
            language=language,
            vad_filter=False,
            condition_on_previous_text=False,
            no_speech_threshold=0.85,
            log_prob_threshold=-1.5,
            compression_ratio_threshold=2.8,
            beam_size=5,
        )

        return filter_faster_whisper_segments(segments)


def create_base() -> FasterWhisperASR:
    return FasterWhisperASR("base")


def create_small() -> FasterWhisperASR:
    return FasterWhisperASR("small")


def create_medium() -> FasterWhisperASR:
    return FasterWhisperASR("medium")


def create_large() -> FasterWhisperASR:
    return FasterWhisperASR("large")


def create_base_translate_en() -> FasterWhisperASR:
    return FasterWhisperASR("base", translate=True)


def create_small_translate_en() -> FasterWhisperASR:
    return FasterWhisperASR("small", translate=True)


def create_medium_translate_en() -> FasterWhisperASR:
    return FasterWhisperASR("medium", translate=True)


def create_large_translate_en() -> FasterWhisperASR:
    return FasterWhisperASR("large", translate=True)
