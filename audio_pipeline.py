"""
Per-session audio pipeline: PCM chunks → Silero VAD → LID or ASR → optional LLM.

When language detection is enabled, each VAD utterance runs LID only (no ASR).
When LID is off, utterances are transcribed with the selected ASR model as before.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from asr_registry import (
    DEFAULT_ASR_MODEL_ID,
    ensure_model_warmed,
    get_asr_model_label,
    get_transcriber,
    is_model_warmed,
    normalize_asr_model_id,
)
from lid_registry import (
    DEFAULT_LID_MODEL_ID,
    ensure_lid_model_warmed,
    get_lid_detector,
    get_lid_model_label,
    is_lid_enabled,
    is_lid_model_warmed,
    normalize_lid_model_id,
)
from lid_utils import format_lid_text
from llm import process_transcript
from silero import SAMPLE_RATE, get_silero_model
from vad import UtteranceSegmenter, VadConfig

log = logging.getLogger("vitt-overlay-server.pipeline")

SendCallback = Callable[[dict[str, Any]], Awaitable[None]]


@dataclass
class AsrTimingRecord:
    asr_model_id: str
    asr_model_label: str
    audio_duration_s: float
    asr_latency_s: float
    text_preview: str
    sessionid: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SessionAudioPipeline:
    def __init__(
        self,
        *,
        conn_id: str,
        send_json: SendCallback,
        sessionid: str = "",
        userid: str = "",
        speaker: str = "Customer",
        asr_model_id: str = DEFAULT_ASR_MODEL_ID,
        lid_model_id: str = DEFAULT_LID_MODEL_ID,
    ) -> None:
        self.conn_id = conn_id
        self.send_json = send_json
        self.sessionid = sessionid
        self.userid = userid
        self.speaker = speaker
        self.asr_model_id = normalize_asr_model_id(asr_model_id)
        self.lid_model_id = normalize_lid_model_id(lid_model_id)

        silero = get_silero_model()
        self._segmenter = UtteranceSegmenter(silero, VadConfig())
        self._chunk_count = 0
        self._byte_count = 0
        self._asr_timings: list[AsrTimingRecord] = []
        self._download_notice_sent: set[str] = set()
        self._ready_notice_sent: set[str] = set()
        self._lid_download_notice_sent: set[str] = set()
        self._lid_ready_notice_sent: set[str] = set()
        self._warmup_lock = asyncio.Lock()
        self._lid_warmup_lock = asyncio.Lock()

    def set_asr_model(self, model_id: str) -> None:
        self.asr_model_id = normalize_asr_model_id(model_id)

    def set_lid_model(self, model_id: str) -> None:
        self.lid_model_id = normalize_lid_model_id(model_id)

    def update_session(self, *, sessionid: str = "", userid: str = "") -> None:
        if sessionid:
            self.sessionid = sessionid
        if userid:
            self.userid = userid

    def get_asr_timings(self) -> list[AsrTimingRecord]:
        return list(self._asr_timings)

    async def _emit_system_transcript(self, text: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        await self.send_json(
            {
                "type": "transcript",
                "text": text,
                "speaker": "System",
                "sessionid": self.sessionid,
                "userid": self.userid,
                "timestamp": ts,
            }
        )

    async def ensure_model_ready(self) -> None:
        """Notify overlay while the selected ASR model downloads/loads."""
        model_id = self.asr_model_id
        if is_model_warmed(model_id):
            return

        async with self._warmup_lock:
            model_id = self.asr_model_id
            if is_model_warmed(model_id):
                return

            model_label = get_asr_model_label(model_id)
            if model_id not in self._download_notice_sent:
                await self._emit_system_transcript(
                    f"Loading {model_label}… first use can take a few minutes."
                )
                self._download_notice_sent.add(model_id)

            try:
                await asyncio.to_thread(ensure_model_warmed, model_id)
            except Exception as exc:
                log.exception("ASR model warmup failed conn=%s model=%s", self.conn_id, model_id)
                detail = str(exc).strip()
                if "gated hugging face model" in detail.lower() or "gated repo" in detail.lower():
                    msg = detail.split("Details:", 1)[0].strip() or detail
                else:
                    msg = f"Failed to load {model_label}. Check server logs."
                await self._emit_system_transcript(msg)
                return

            if not is_model_warmed(model_id):
                log.warning(
                    "ASR warmup finished but model not marked ready conn=%s model=%s",
                    self.conn_id,
                    model_id,
                )
                return

            if self.asr_model_id != model_id:
                log.info(
                    "ASR model changed during warmup conn=%s warmed=%s selected=%s",
                    self.conn_id,
                    model_id,
                    self.asr_model_id,
                )
                return

            if model_id not in self._ready_notice_sent:
                await self._emit_system_transcript(f"{model_label} is ready.")
                self._ready_notice_sent.add(model_id)

    async def ensure_lid_model_ready(self) -> None:
        """Notify overlay while the selected LID model downloads/loads."""
        model_id = self.lid_model_id
        if not is_lid_enabled(model_id) or is_lid_model_warmed(model_id):
            return

        async with self._lid_warmup_lock:
            model_id = self.lid_model_id
            if not is_lid_enabled(model_id) or is_lid_model_warmed(model_id):
                return

            model_label = get_lid_model_label(model_id)
            if model_id not in self._lid_download_notice_sent:
                await self._emit_system_transcript(
                    f"Loading {model_label}… first use can take a few minutes."
                )
                self._lid_download_notice_sent.add(model_id)

            try:
                await asyncio.to_thread(ensure_lid_model_warmed, model_id)
            except ModuleNotFoundError as exc:
                log.exception("LID model warmup failed conn=%s model=%s", self.conn_id, model_id)
                hint = str(exc).strip() or "Missing Python dependency."
                await self._emit_system_transcript(f"Failed to load {model_label}. {hint}")
                return
            except Exception:
                log.exception("LID model warmup failed conn=%s model=%s", self.conn_id, model_id)
                await self._emit_system_transcript(f"Failed to load {model_label}. Check server logs.")
                return

            if not is_lid_model_warmed(model_id):
                log.warning(
                    "LID warmup finished but model not marked ready conn=%s model=%s",
                    self.conn_id,
                    model_id,
                )
                return

            if self.lid_model_id != model_id:
                log.info(
                    "LID model changed during warmup conn=%s warmed=%s selected=%s",
                    self.conn_id,
                    model_id,
                    self.lid_model_id,
                )
                return

            if model_id not in self._lid_ready_notice_sent:
                await self._emit_system_transcript(f"{model_label} is ready.")
                self._lid_ready_notice_sent.add(model_id)

    async def ensure_models_ready(self) -> None:
        await self.ensure_model_ready()
        await self.ensure_lid_model_ready()

    async def push_pcm(self, pcm_bytes: bytes) -> None:
        self._chunk_count += 1
        self._byte_count += len(pcm_bytes)

        pcm = np.frombuffer(pcm_bytes, dtype=np.int16)
        utterances = self._segmenter.push(pcm)

        if self._chunk_count == 1 or self._chunk_count % 25 == 0:
            log.info(
                "pcm-buffer conn=%s session=%s chunk=%s bytes=%s utterances_pending=%s",
                self.conn_id,
                self.sessionid,
                self._chunk_count,
                self._byte_count,
                len(utterances),
            )

        for utterance in utterances:
            asyncio.create_task(self._process_utterance(utterance))

    async def flush(self) -> None:
        for utterance in self._segmenter.flush():
            await self._process_utterance(utterance)

    async def _process_utterance(self, utterance: np.ndarray) -> None:
        if is_lid_enabled(self.lid_model_id):
            await self._detect_language_and_emit(utterance)
            return
        await self._transcribe_and_emit(utterance)

    def _log_timing_summary(self, record: AsrTimingRecord) -> None:
        log.info(
            "ASR timing | model=%s (%s) | latency=%.3fs | audio=%.2fs | rtf=%.2fx | preview=%r",
            record.asr_model_label,
            record.asr_model_id,
            record.asr_latency_s,
            record.audio_duration_s,
            record.asr_latency_s / record.audio_duration_s if record.audio_duration_s else 0.0,
            record.text_preview,
        )

        by_model: dict[str, list[float]] = {}
        for item in self._asr_timings:
            by_model.setdefault(item.asr_model_id, []).append(item.asr_latency_s)

        summary_parts = []
        for model_id, latencies in by_model.items():
            avg = sum(latencies) / len(latencies)
            summary_parts.append(
                f"{get_asr_model_label(model_id)}: n={len(latencies)} avg={avg:.3f}s"
            )
        log.info("ASR timing summary conn=%s session=%s | %s", self.conn_id, self.sessionid, " | ".join(summary_parts))

    async def _detect_language_and_emit(self, utterance: np.ndarray) -> None:
        duration_s = utterance.size / SAMPLE_RATE
        model_id = self.lid_model_id
        model_label = get_lid_model_label(model_id)

        log.info(
            "Silero VAD utterance end | conn=%s session=%s | audio=%.2fs | lid_model=%s (%s)",
            self.conn_id,
            self.sessionid,
            duration_s,
            model_label,
            model_id,
        )

        if not is_lid_model_warmed(model_id):
            await self.ensure_lid_model_ready()

        t0 = time.perf_counter()
        try:
            detector = get_lid_detector(model_id)
            if detector is None:
                return
            result = await asyncio.to_thread(detector.detect, utterance)
        except Exception:
            elapsed = time.perf_counter() - t0
            log.exception(
                "LID failed | model=%s (%s) | latency=%.3fs | conn=%s session=%s",
                model_label,
                model_id,
                elapsed,
                self.conn_id,
                self.sessionid,
            )
            return

        lid_latency_s = time.perf_counter() - t0
        lid_latency_ms = round(lid_latency_s * 1000, 1)
        audio_duration_ms = round(duration_s * 1000, 1)
        ts = datetime.now(timezone.utc).isoformat()

        if not result.language_name:
            log.info(
                "LID empty | model=%s (%s) | latency=%.3fs | audio=%.2fs | conn=%s",
                model_label,
                model_id,
                lid_latency_s,
                duration_s,
                self.conn_id,
            )
            return

        log.info(
            "LID result | model=%s (%s) | latency=%.3fs | audio=%.2fs | rtf=%.2fx | language=%s code=%s conf=%.3f",
            model_label,
            model_id,
            lid_latency_s,
            duration_s,
            lid_latency_s / duration_s if duration_s else 0.0,
            result.language_name,
            result.language_code,
            result.confidence,
        )

        text = format_lid_text(result)
        await self.send_json(
            {
                "type": "language-detection",
                "text": text,
                "language": result.language_name,
                "languageCode": result.language_code,
                "confidence": round(result.confidence, 4),
                "speaker": "Language ID",
                "sessionid": self.sessionid,
                "userid": self.userid,
                "lidModel": model_id,
                "lidModelLabel": model_label,
                "lidLatencyMs": lid_latency_ms,
                "audioDurationMs": audio_duration_ms,
                "timestamp": ts,
            }
        )

    async def _transcribe_and_emit(self, utterance: np.ndarray) -> None:
        duration_s = utterance.size / SAMPLE_RATE
        model_id = self.asr_model_id
        model_label = get_asr_model_label(model_id)

        log.info(
            "Silero VAD utterance end | conn=%s session=%s | audio=%.2fs samples=%s | asr_model=%s (%s)",
            self.conn_id,
            self.sessionid,
            duration_s,
            utterance.size,
            model_label,
            model_id,
        )

        if not is_model_warmed(model_id):
            await self.ensure_model_ready()

        t0 = time.perf_counter()
        try:
            transcriber = get_transcriber(model_id)
            text = await asyncio.to_thread(transcriber.transcribe, utterance)
        except Exception:
            elapsed = time.perf_counter() - t0
            log.exception(
                "ASR failed | model=%s (%s) | latency=%.3fs | conn=%s session=%s",
                model_label,
                model_id,
                elapsed,
                self.conn_id,
                self.sessionid,
            )
            return

        asr_latency_s = time.perf_counter() - t0
        asr_latency_ms = round(asr_latency_s * 1000, 1)
        audio_duration_ms = round(duration_s * 1000, 1)
        ts = datetime.now(timezone.utc).isoformat()

        preview = text if len(text) <= 80 else f"{text[:77]}..."
        record = AsrTimingRecord(
            asr_model_id=model_id,
            asr_model_label=model_label,
            audio_duration_s=duration_s,
            asr_latency_s=asr_latency_s,
            text_preview=preview or "(empty)",
            sessionid=self.sessionid,
        )
        self._asr_timings.append(record)
        self._log_timing_summary(record)

        if not text:
            log.info(
                "ASR empty | model=%s (%s) | latency=%.3fs | audio=%.2fs | conn=%s",
                model_label,
                model_id,
                asr_latency_s,
                duration_s,
                self.conn_id,
            )
            return

        await self.send_json(
            {
                "type": "transcript",
                "text": text,
                "speaker": self.speaker,
                "sessionid": self.sessionid,
                "userid": self.userid,
                "asrModel": model_id,
                "asrModelLabel": model_label,
                "asrLatencyMs": asr_latency_ms,
                "audioDurationMs": audio_duration_ms,
                "timestamp": ts,
            }
        )

        llm_result = await process_transcript(
            text,
            sessionid=self.sessionid,
            userid=self.userid,
        )
        if llm_result:
            await self.send_json(
                {
                    "type": "chat-with-ai-response",
                    "transcript": llm_result.get("transcript"),
                    "ai_prompt": llm_result.get("ai_prompt"),
                    "ai_chat": llm_result.get("ai_chat"),
                    "res_timestamp": ts,
                    "sessionid": self.sessionid,
                }
            )
