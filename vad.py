"""
Streaming utterance segmentation using Silero VAD.

Feed 200 ms PCM chunks (3200 samples @ 16 kHz). Completed utterances are
returned when ~500 ms of consecutive silence is detected after speech —
not on a fixed timer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from silero import FRAME_SAMPLES, SAMPLE_RATE, SileroVAD


@dataclass
class VadConfig:
    sample_rate: int = SAMPLE_RATE
    frame_samples: int = FRAME_SAMPLES
    speech_threshold: float = 0.5
    silence_duration_ms: int = 500
    min_speech_duration_ms: int = 250


class UtteranceSegmenter:
    """
    State machine: IDLE → SPEAKING → (silence detected) → emit utterance.

    push() accepts arbitrary-length int16 PCM and internally splits into
    512-sample Silero frames.
    """

    def __init__(self, silero: SileroVAD, config: VadConfig | None = None) -> None:
        self.silero = silero
        self.config = config or VadConfig()

        frame_ms = self.config.frame_samples * 1000 / self.config.sample_rate
        self._silence_frames_required = max(
            1, int(round(self.config.silence_duration_ms / frame_ms))
        )
        self._min_speech_frames = max(
            1, int(round(self.config.min_speech_duration_ms / frame_ms))
        )

        self._frame_remainder = np.array([], dtype=np.int16)
        self._utterance_chunks: list[np.ndarray] = []
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._in_speech = False

    def push(self, pcm_int16: np.ndarray) -> list[np.ndarray]:
        """Feed PCM int16 audio; return zero or more completed utterances."""
        if pcm_int16.size == 0:
            return []

        pcm = pcm_int16.astype(np.int16, copy=False)
        if self._frame_remainder.size:
            pcm = np.concatenate([self._frame_remainder, pcm])
            self._frame_remainder = np.array([], dtype=np.int16)

        completed: list[np.ndarray] = []
        full_frames = pcm.size // self.config.frame_samples
        if full_frames == 0:
            self._frame_remainder = pcm
            return completed

        process_len = full_frames * self.config.frame_samples
        frames = pcm[:process_len].reshape(full_frames, self.config.frame_samples)
        self._frame_remainder = pcm[process_len:]

        for frame in frames:
            utterance = self._process_frame(frame)
            if utterance is not None:
                completed.append(utterance)

        return completed

    def flush(self) -> list[np.ndarray]:
        """Emit any in-progress utterance when the session ends."""
        completed: list[np.ndarray] = []

        if self._in_speech and self._speech_frame_count >= self._min_speech_frames:
            utterance = self._concat_utterance()
            if utterance.size:
                completed.append(utterance)

        self._reset_utterance()
        self._frame_remainder = np.array([], dtype=np.int16)
        return completed

    def _process_frame(self, frame: np.ndarray) -> np.ndarray | None:
        prob = self.silero.speech_probability(frame)
        is_speech = prob >= self.config.speech_threshold

        if is_speech:
            if not self._in_speech:
                self._in_speech = True
                self._utterance_chunks = []

            self._utterance_chunks.append(frame.copy())
            self._speech_frame_count += 1
            self._silence_frame_count = 0
            return None

        if not self._in_speech:
            return None

        # Inside an utterance but this frame is silent — keep it for natural pauses.
        self._utterance_chunks.append(frame.copy())
        self._silence_frame_count += 1

        if (
            self._speech_frame_count >= self._min_speech_frames
            and self._silence_frame_count >= self._silence_frames_required
        ):
            utterance = self._concat_utterance()
            self._reset_utterance()
            return utterance if utterance.size else None

        return None

    def _concat_utterance(self) -> np.ndarray:
        if not self._utterance_chunks:
            return np.array([], dtype=np.int16)
        return np.concatenate(self._utterance_chunks)

    def _reset_utterance(self) -> None:
        self._utterance_chunks = []
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._in_speech = False
