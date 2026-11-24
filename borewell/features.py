"""Frame-level features shared by dataset, training and detect_ml. No global state."""
from __future__ import annotations

import numpy as np
from scipy.fft import dct, rfft

from borewell.preprocess import preprocess

SR = 16000
WIN = 1024    # 64 ms at 16 kHz
HOP = 256     # 16 ms
N_MELS = 40
N_MFCC = 13
FLOOR_PCT = 10.0   # per-band percentile of log-mel taken as the noise floor
FEATURE_NAMES = [f"mfcc{i}" for i in range(N_MFCC)] + ["flux", "d_flux", "level"]


def prepare(x: np.ndarray, sr: int) -> np.ndarray:
    """Run the repo's preprocess and verify the alignment frame_times relies on."""
    if sr != SR:
        raise ValueError(f"expected {SR} Hz, got {sr}")
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(preprocess(x, sr))
    if y.ndim != 1 or len(y) != len(x):
        raise ValueError(f"preprocess changed shape {x.shape} -> {y.shape}; "
                         "frame times would be misaligned with labels")
    return y.astype(np.float32)


def _hz2mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel2hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int = WIN, n_mels: int = N_MELS,
                   fmin: float = 100.0, fmax: float = 7000.0) -> np.ndarray:
    hz = _mel2hz(np.linspace(_hz2mel(fmin), _hz2mel(fmax), n_mels + 2))
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for i in range(n_mels):
        lo, mid, hi = bins[i], bins[i + 1], bins[i + 2]
        mid = max(mid, lo + 1)
        hi = min(max(hi, mid + 1), n_bins)
        fb[i, lo:mid] = np.linspace(0.0, 1.0, mid - lo, endpoint=False)
        fb[i, mid:hi] = np.linspace(1.0, 0.0, hi - mid, endpoint=False)
    return fb


def frame_signal(x: np.ndarray, win: int = WIN, hop: int = HOP) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def frame_times(n_frames: int, sr: int, win: int = WIN, hop: int = HOP) -> np.ndarray:
    """Centre time (s) of each frame."""
    return (np.arange(n_frames) * hop + win / 2.0) / sr


def noise_floor(lm: np.ndarray, pct: float = FLOOR_PCT) -> np.ndarray:
    """Per-mel-band floor of one recording. Events are short, so a low percentile
    over time tracks the background, not the splash."""
    return np.percentile(lm, pct, axis=0).astype(np.float32)


def logmel(x: np.ndarray, sr: int, subtract_floor: bool = True) -> np.ndarray:
    """(n_frames, N_MELS) log-mel, floor-subtracted by default.
    Subtraction cancels any constant gain (scaling x by g adds 2*ln g to every
    bin), so peak-normalised synthetic and un-normalised real audio match."""
    frames = frame_signal(x) * np.hanning(WIN).astype(np.float32)
    power = np.abs(rfft(frames, axis=1)) ** 2
    lm = np.log(power @ mel_filterbank(sr).T + 1e-10).astype(np.float32)
    return lm - noise_floor(lm) if subtract_floor else lm


def mfcc_flux_features(x: np.ndarray, sr: int) -> np.ndarray:
    """(n_frames, len(FEATURE_NAMES)): MFCC, spectral flux, delta flux, level.
    All computed from the floor-subtracted log-mel, so mfcc0 and level are
    height above the background, not absolute loudness."""
    lm = logmel(x, sr)
    mfcc = dct(lm, type=2, axis=1, norm="ortho")[:, :N_MFCC]
    flux = np.maximum(np.diff(lm, axis=0, prepend=lm[:1]), 0.0).sum(axis=1)
    d_flux = np.diff(flux, prepend=flux[:1])
    level = lm.mean(axis=1)
    return np.column_stack([mfcc, flux, d_flux, level]).astype(np.float32)
