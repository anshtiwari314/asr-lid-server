"""
Voxlect Indic LID — Whisper-small + LoRA, 22 Indic languages + Indian English.

HF model: tiantiaf/voxlect-indic-lid-whisper-small
"""

from __future__ import annotations

import os

from lid_whisper_wrapper import WhisperLoRaLID

HF_MODEL = os.getenv("VOXLECT_INDIC_LID_MODEL", "tiantiaf/voxlect-indic-lid-whisper-small")


class VoxlectIndicLID(WhisperLoRaLID):
    def __init__(self) -> None:
        super().__init__(HF_MODEL, "voxlect-indic-lid")


def create() -> VoxlectIndicLID:
    return VoxlectIndicLID()
