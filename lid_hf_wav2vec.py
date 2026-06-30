"""
Shared Hugging Face Wav2Vec2 sequence-classification LID backend.

Used by Meta MMS-LID and IndicSUPERB-style Indian-language LID models.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
import torch

from lid_utils import LIDResult, normalize_hf_lid_label, pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.lid.hf-wav2vec")

_shared: dict[str, tuple[Any, Any]] = {}
_shared_lock = threading.Lock()


class HfWav2VecLID:
    def __init__(self, hf_model_id: str, registry_id: str) -> None:
        self.hf_model_id = hf_model_id
        self.model_id = registry_id
        self._processor = None
        self._model = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._processor is not None and self._model is not None:
            return self._processor, self._model

        cache_key = self.hf_model_id
        if cache_key in _shared:
            self._processor, self._model = _shared[cache_key]
            return self._processor, self._model

        with _shared_lock:
            if cache_key in _shared:
                self._processor, self._model = _shared[cache_key]
                return self._processor, self._model

            try:
                from transformers import AutoFeatureExtractor, Wav2Vec2ForSequenceClassification
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "transformers is required for Hugging Face LID models. "
                    "Install with: ~/venv/bin/pip install transformers"
                ) from exc

            log.info(
                "Loading HF Wav2Vec LID model=%s (%s) device=%s",
                self.hf_model_id,
                self.model_id,
                self._device,
            )
            processor = AutoFeatureExtractor.from_pretrained(self.hf_model_id)
            model = Wav2Vec2ForSequenceClassification.from_pretrained(self.hf_model_id)
            model.to(self._device)
            model.eval()
            _shared[cache_key] = (processor, model)
            self._processor = processor
            self._model = model
            return processor, model

    def warmup(self) -> None:
        silence = np.zeros(16_000, dtype=np.int16)
        self.detect(silence)

    def detect(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> LIDResult:
        if pcm_int16.size == 0:
            return LIDResult("", "unknown", 0.0)

        if sample_rate != 16_000:
            raise ValueError("HF Wav2Vec LID expects 16 kHz audio")

        processor, model = self._ensure_loaded()
        audio = pcm_int16_to_float32(pcm_int16)
        inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}

        with torch.inference_mode():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)
            idx = int(probs.argmax(dim=-1).item())
            confidence = float(probs[0, idx].item())

        label = str(model.config.id2label.get(idx, idx))
        code, name = normalize_hf_lid_label(label)
        return LIDResult(language_code=code, language_name=name, confidence=confidence)
