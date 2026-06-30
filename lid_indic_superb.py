"""
AI4Bharat IndicSUPERB-style spoken language identification.

IndicSUPERB trains IndicWav2Vec + a linear classifier on the Kathbath dataset
for 12 Indian languages, but does not publish a single ready-made inference
checkpoint. This backend uses ``onecxi/vakgyata-base``, a Wav2Vec2 classifier
trained for the same 12-language Indian LID task.

Override with ``INDIC_SUPERB_LID_MODEL`` if you have a custom HF checkpoint.
"""

from __future__ import annotations

import os

from lid_hf_wav2vec import HfWav2VecLID

HF_MODEL = os.getenv("INDIC_SUPERB_LID_MODEL", "onecxi/vakgyata-base")


class IndicSuperbLID(HfWav2VecLID):
    def __init__(self) -> None:
        super().__init__(HF_MODEL, "indic-superb-lid")


def create() -> IndicSuperbLID:
    return IndicSuperbLID()
