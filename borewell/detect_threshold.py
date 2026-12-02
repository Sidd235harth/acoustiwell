"""Adaptive energy-envelope event detector."""

from typing import Any

import numpy as np
from scipy.ndimage import median_filter

from . import Event
from .preprocess import preprocess


def detect_events_with_info(x: np.ndarray, sr: int, **cfg: Any) -> tuple[list[Event], dict[str, Any]]:
    """Detect splash and candidate echo events and return threshold diagnostics."""
    band = cfg.get("band", (100, min(7000, sr * 0.45)))
    raw = np.asarray(x, dtype=np.float32).reshape(-1)
    raw_peak = float(np.max(np.abs(raw))) if raw.size else 0.0
    raw_rms = float(np.sqrt(np.mean(raw * raw))) if raw.size else 0.0
    audio = preprocess(raw, sr, band)
    filtered_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    frame_ms = float(cfg.get("frame_ms", 2.0))
    frame = max(8, int(frame_ms * sr / 1000))
    usable = (audio.size // frame) * frame
    energy = (
        np.sqrt(np.mean(audio[:usable].reshape(-1, frame) ** 2, axis=1))
        if usable > 0
        else np.empty(0, dtype=np.float32)
    )
    info: dict[str, Any] = {
        "sample_rate_hz": int(sr),
        "duration_s": round(raw.size / sr, 4) if sr > 0 else 0.0,
        "raw_peak_amplitude": round(raw_peak, 6),
        "raw_rms_dbfs": round(20.0 * float(np.log10(max(raw_rms, 1e-9))), 2),
        "filtered_peak_amplitude": round(filtered_peak, 6),
        "bandpass_hz": [float(band[0]), float(band[1])],
        "frame_ms": frame_ms,
        "min_gap_ms": float(cfg.get("min_gap_ms", 20.0)),
        "threshold_floor": float(cfg.get("threshold_floor", 0.035)),
        "baseline_median": 0.0,
        "mad": 0.0,
        "adaptive_threshold": float(cfg.get("threshold_floor", 0.035)),
        "raw_candidates": [],
    }
    if not energy.size:
        return [], info

    baseline = median_filter(energy, size=max(3, int(0.2 * sr / frame) | 1), mode="nearest")
    residual = np.maximum(energy - baseline, 0)
    med = float(np.median(residual))
    mad = float(np.median(np.abs(residual - med)))
    threshold = max(info["threshold_floor"], med + 5.0 * 1.4826 * mad)
    info["baseline_median"] = round(med, 6)
    info["mad"] = round(mad, 6)
    info["adaptive_threshold"] = round(threshold, 6)

    active = residual > threshold
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False])
    min_gap = int(info["min_gap_ms"] * sr / (1000 * frame))
    groups: list[tuple[int, int]] = []
    for start, end in zip(starts, ends):
        if groups and start - groups[-1][1] <= min_gap:
            groups[-1] = (groups[-1][0], int(end))
        else:
            groups.append((int(start), int(end)))
    if not groups:
        return [], info

    peaks = [max(float(np.max(residual[a:b + 1])), 0.0) for a, b in groups]
    scale = max(max(peaks), 1e-12)
    splash_idx = int(np.argmax(peaks))

    raw_candidates: list[dict[str, Any]] = []
    events: list[Event] = []
    for i, ((a, b), peak_val) in enumerate(zip(groups, peaks)):
        t_s = (a + int(np.argmax(residual[a:b + 1]))) * frame / sr
        strength = min(1.0, peak_val / scale)
        role = "splash" if i == splash_idx else ("pre_splash" if i < splash_idx else "echo_candidate")
        raw_candidates.append(
            {
                "role": role,
                "t_s": round(float(t_s), 6),
                "residual_rms": round(float(peak_val), 6),
                "strength": round(float(strength), 4),
            }
        )
        if i >= splash_idx:
            events.append(Event("splash" if i == splash_idx else "echo", t_s, strength))

    info["raw_candidates"] = raw_candidates
    return events, info


def detect_events(x: np.ndarray, sr: int, **cfg: Any) -> list[Event]:
    """Detect splash and candidate echo events (contract signature)."""
    events, _ = detect_events_with_info(x, sr, **cfg)
    return events
