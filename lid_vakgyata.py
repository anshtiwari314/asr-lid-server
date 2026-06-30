"""
OneCXI Vakgyata LID — Wav2Vec2 Indian language identification.

HF model: onecxi/open-vakgyata (override with VAKGYATA_LID_MODEL for tiny/mini/small/base).
"""

from __future__ import annotations

import os

from lid_hf_wav2vec import HfWav2VecLID

HF_MODEL = os.getenv("VAKGYATA_LID_MODEL", "onecxi/open-vakgyata")


class VakgyataLID(HfWav2VecLID):
    def __init__(self) -> None:
        super().__init__(HF_MODEL, "vakgyata-lid")


def create() -> VakgyataLID:
    return VakgyataLID()
