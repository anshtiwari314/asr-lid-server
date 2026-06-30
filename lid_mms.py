"""
Meta MMS language identification (Massively Multilingual Speech).

HF models: facebook/mms-lid-{126,256,512,1024,2048}
Default: mms-lid-126 (126 languages, ~1B params).
"""

from __future__ import annotations

import os

from lid_hf_wav2vec import HfWav2VecLID

HF_MODEL = os.getenv("MMS_LID_MODEL", "facebook/mms-lid-126")


class MetaMmsLID(HfWav2VecLID):
    def __init__(self) -> None:
        super().__init__(HF_MODEL, "meta-mms-lid")


def create() -> MetaMmsLID:
    return MetaMmsLID()
