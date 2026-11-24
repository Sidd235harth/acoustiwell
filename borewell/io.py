"""Audio and metadata loading helpers."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] != 1:
        raise ValueError("Expected mono WAV audio")
    return np.clip(audio[:, 0], -1.0, 1.0), int(sample_rate)


def load_meta(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)
