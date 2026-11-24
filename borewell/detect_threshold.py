"""Adaptive energy-envelope event detector."""

import numpy as np
from scipy.ndimage import median_filter

from . import Event
from .preprocess import preprocess


def detect_events(x: np.ndarray, sr: int, **cfg) -> list[Event]:
    audio = preprocess(x, sr, cfg.get("band", (100, min(7000, sr * 0.45))))
    frame = max(8, int(cfg.get("frame_ms", 2) * sr / 1000))
    energy = np.sqrt(np.mean(np.pad(audio[: audio.size // frame * frame].reshape(-1, frame) ** 2,
                                    ((0, 0), (0, 0)), mode="constant"), axis=1))
    if not energy.size:
        return []
    baseline = median_filter(energy, size=max(3, int(0.2 * sr / frame) | 1), mode="nearest")
    residual = np.maximum(energy - baseline, 0)
    med = float(np.median(residual))
    mad = float(np.median(np.abs(residual - med)))
    threshold = max(float(cfg.get("threshold_floor", 0.035)), med + 5 * 1.4826 * mad)
    active = residual > threshold
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False])
    min_gap = int(cfg.get("min_gap_ms", 35) * sr / (1000 * frame))
    groups: list[tuple[int, int]] = []
    for start, end in zip(starts, ends):
        if groups and start - groups[-1][1] <= min_gap:
            groups[-1] = (groups[-1][0], int(end))
        else:
            groups.append((int(start), int(end)))
    if not groups:
        return []
    peaks = [max(float(np.max(residual[a:b + 1])), 0.0) for a, b in groups]
    scale = max(max(peaks), 1e-12)
    events = [Event("splash" if i == 0 else "echo", (a + int(np.argmax(residual[a:b + 1]))) * frame / sr,
                    min(1.0, p / scale)) for i, ((a, b), p) in enumerate(zip(groups, peaks))]
    return events
