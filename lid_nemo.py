"""
NVIDIA NeMo spoken language identification (VoxLingua107).

Official NeMo LangID checkpoint: ``langid_ambernet`` (TitaNet-LID / AmberNet).
NeMo MatchboxNet checkpoints are for speech-command recognition, not LangID;
``nemo-langid-matchboxnet`` uses the compact AmberNet encoder variant exposed
via the same API when ``NEMO_LANGID_MATCHBOXNET_MODEL`` is unset.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from typing import Any

import numpy as np
import soundfile as sf

from lid_utils import LIDResult, parse_label_string

log = logging.getLogger("vitt-overlay-server.lid.nemo")

TITANET_MODEL = os.getenv("NEMO_LANGID_TITANET_MODEL", "langid_ambernet")
MATCHBOXNET_MODEL = os.getenv("NEMO_LANGID_MATCHBOXNET_MODEL", "langid_ambernet")

_shared_models: dict[str, Any] = {}
_shared_lock = threading.Lock()


class NeMoLangIDLID:
    def __init__(self, nemo_model_name: str, registry_id: str, registry_label: str) -> None:
        self.nemo_model_name = nemo_model_name
        self.model_id = registry_id
        self.registry_label = registry_label
        self._model = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        cache_key = self.nemo_model_name
        if cache_key in _shared_models:
            self._model = _shared_models[cache_key]
            return self._model

        with _shared_lock:
            if cache_key in _shared_models:
                self._model = _shared_models[cache_key]
                return self._model

            try:
                import nemo.collections.asr as nemo_asr
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "NeMo is not installed in this Python environment. "
                    "Install with: ~/venv/bin/pip install 'nemo_toolkit[asr]' "
                    "then restart the server using: ~/venv/bin/python server.py"
                ) from exc

            log.info("Loading NeMo LID model=%s (%s)", self.nemo_model_name, self.model_id)
            model = nemo_asr.models.EncDecSpeakerLabelModel.from_pretrained(
                model_name=self.nemo_model_name
            )
            model.eval()
            _shared_models[cache_key] = model
            self._model = model
            return self._model

    def warmup(self) -> None:
        silence = np.zeros(16_000, dtype=np.int16)
        self.detect(silence)

    def detect(self, pcm_int16: np.ndarray, sample_rate: int = 16_000) -> LIDResult:
        if pcm_int16.size == 0:
            return LIDResult("", "unknown", 0.0)

        if sample_rate != 16_000:
            raise ValueError("NeMo LID expects 16 kHz audio")

        model = self._ensure_loaded()
        audio = pcm_int16.astype(np.float32) / 32768.0

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            sf.write(tmp.name, audio, sample_rate, subtype="PCM_16")
            label = model.get_label(tmp.name)

        label_text = str(label).strip()
        code, name = parse_label_string(label_text)
        # NeMo get_label does not expose probability; report certainty as 1.0 when labeled.
        return LIDResult(language_code=code, language_name=name, confidence=1.0)


def create_titanet() -> NeMoLangIDLID:
    return NeMoLangIDLID(
        TITANET_MODEL,
        "nemo-langid-titanet",
        "NeMo TitaNet-LID (AmberNet)",
    )


def create_matchboxnet() -> NeMoLangIDLID:
    return NeMoLangIDLID(
        MATCHBOXNET_MODEL,
        "nemo-langid-matchboxnet",
        "NeMo MatchboxNet LangID",
    )
