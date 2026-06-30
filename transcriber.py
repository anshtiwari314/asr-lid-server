"""
Backward-compatible entry point — delegates to asr_registry.

Use get_transcriber(model_id) to load the model selected in overlay settings.
"""

from __future__ import annotations

from asr_registry import (
    DEFAULT_ASR_MODEL_ID,
    get_transcriber,
    list_asr_models,
    normalize_asr_model_id,
)

__all__ = [
    "DEFAULT_ASR_MODEL_ID",
    "get_transcriber",
    "list_asr_models",
    "normalize_asr_model_id",
]
