"""Signal conditioning."""

import numpy as np
from scipy.signal import butter, sosfiltfilt


def preprocess(x: np.ndarray, sr: int, band: tuple[float, float] = (100, 7000)) -> np.ndarray:
    audio = np.asarray(x, dtype=np.float32).reshape(-1)
    if sr <= 0 or audio.size < 16:
        raise ValueError("Audio must contain at least 16 samples and sr must be positive")
    low, high = band
    nyquist = sr / 2
    if not 0 < low < high < nyquist:
        raise ValueError("Band edges must satisfy 0 < low < high < Nyquist")
    filtered = sosfiltfilt(butter(4, (low, high), btype="bandpass", fs=sr, output="sos"), audio)
    peak = float(np.max(np.abs(filtered)))
    return (filtered / peak).astype(np.float32) if peak > 1e-12 else filtered.astype(np.float32)
