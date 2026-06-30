"""
SpeechBrain ECAPA-TDNN language ID (VoxLingua107).

HF model: speechbrain/lang-id-voxlingua107-ecapa
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numpy as np
import torch

from lid_utils import LIDResult, parse_label_string, pcm_int16_to_float32

log = logging.getLogger("vitt-overlay-server.lid.speechbrain-ecapa")

HF_MODEL = os.getenv("SPEECHBRAIN_LID_MODEL", "speechbrain/lang-id-voxlingua107-ecapa")
CACHE_DIR = os.getenv(
    "SPEECHBRAIN_LID_CACHE",
    os.path.join(os.path.expanduser("~"), ".cache", "speechbrain", "lang-id-ecapa"),
)

_shared_classifier: Any = None
_shared_lock = threading.Lock()


class SpeechBrainEcapaLID:
    model_id = "speechbrain-ecapa-voxlingua107"

    def _ensure_loaded(self) -> Any:
        global _shared_classifier

        if _shared_classifier is not None:
            return _shared_classifier

        with _shared_lock:
            if _shared_classifier is not None:
                return _shared_classifier

            from speechbrain.inference.classifiers import EncoderClassifier

            device = "cuda" if torch.cuda.is_available() else "cpu"
            log.info("Loading SpeechBrain LID model=%s device=%s", HF_MODEL, device)
            _shared_classifier = EncoderClassifier.from_hparams(
                source=HF_MODEL,
                savedir=CACHE_DIR,
                run_opts={"device": device},
            )
            return _shared_classifier

    def warmup(self) -> None:
        silence = np.zeros(16_000, dtype=np.int16)
        self.detect(silence)

    def detect(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> LIDResult:
        if pcm_int16.size == 0:
            return LIDResult("", "unknown", 0.0)

        if sample_rate != 16_000:
            raise ValueError("SpeechBrain LID expects 16 kHz audio")

        classifier = self._ensure_loaded()
        audio = pcm_int16_to_float32(pcm_int16)
        signal = torch.from_numpy(audio).unsqueeze(0)

        with torch.inference_mode():
            _scores, prob, _index, labels = classifier.classify_batch(signal)

        confidence = float(prob.exp().item()) if prob.numel() else 0.0
        label = str(labels[0]) if labels else ""
        code, name = parse_label_string(label)
        return LIDResult(language_code=code, language_name=name, confidence=confidence)


def create() -> SpeechBrainEcapaLID:
    return SpeechBrainEcapaLID()
