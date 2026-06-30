"""
Code-Switched LoRA LID — Whisper-large-v3 + LoRA on IndicVoices.

HF model: vignesh-trustt/whisper-v3-large-IndicVoices
Classifies 22 Indic languages + Indian English from code-mixed speech.
"""

from __future__ import annotations

import os

from lid_whisper_wrapper import WhisperLoRaLID

HF_MODEL = os.getenv(
    "CODESWITCH_LORA_LID_MODEL",
    "vignesh-trustt/whisper-v3-large-IndicVoices",
)


class CodeSwitchLoRaLID(WhisperLoRaLID):
    def __init__(self) -> None:
        super().__init__(HF_MODEL, "codeswitch-lora-lid")


def create() -> CodeSwitchLoRaLID:
    return CodeSwitchLoRaLID()
