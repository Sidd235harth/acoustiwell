"""Multi-drop segmentation and multi-trial consensus depth & confidence estimation."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import find_peaks

from .preprocess import preprocess


def split_drop_segments(
    audio: np.ndarray,
    sr: int,
    min_drop_gap_s: float = 1.2,
    min_rel_peak: float = 0.35,
) -> list[tuple[float, np.ndarray]]:
    """Split a long recording containing multiple stone drops into (start_s, audio) segments."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    arr = arr.reshape(-1)
    if sr <= 0 or arr.size < max(16, int(1.5 * sr)):
        return [(0.0, arr)]

    filtered = preprocess(arr, sr, (100, min(7000, sr * 0.45)))
    frame = max(16, int(0.01 * sr))  # 10 ms RMS bins to locate separate drop splashes
    usable = (filtered.size // frame) * frame
    if usable == 0:
        return [(0.0, arr)]

    env = np.sqrt(np.mean(filtered[:usable].reshape(-1, frame) ** 2, axis=1))
    max_env = float(np.max(env))
    if max_env <= 1e-8:
        return [(0.0, arr)]

    min_dist = max(1, int(round(min_drop_gap_s * sr / frame)))
    peaks, _ = find_peaks(env, height=min_rel_peak * max_env, distance=min_dist)
    if peaks.size <= 1:
        return [(0.0, arr)]

    drop_times = [float(p * frame / sr) for p in peaks]
    segments: list[tuple[float, np.ndarray]] = []
    for idx, t_drop in enumerate(drop_times):
        prev_end = 0.0 if idx == 0 else drop_times[idx - 1] + 0.85
        start_s = max(prev_end, t_drop - 0.6)
        next_limit = arr.size / sr if idx + 1 >= len(drop_times) else drop_times[idx + 1] - 0.15
        end_s = min(next_limit, t_drop + 2.0)
        i0 = max(0, int(round(start_s * sr)))
        i1 = min(arr.size, int(round(end_s * sr)))
        if i1 - i0 >= int(0.8 * sr):
            segments.append((round(i0 / sr, 4), arr[i0:i1]))

    return segments if len(segments) >= 2 else [(0.0, arr)]


def aggregate_trials(
    trials: list[dict[str, Any]],
    agreement_tol_frac: float = 0.05,
    target_trials: int = 4,
) -> dict[str, Any]:
    """Compute consensus depth and combined confidence across repeated drop tests."""
    total = len(trials)
    if total == 0:
        return {
            "total_trials": 0,
            "valid_trials": 0,
            "agreeing_trials": 0,
            "consensus_depth_m": None,
            "mean_depth_m": None,
            "std_depth_m": None,
            "spread_pct": None,
            "multi_confidence": 0.0,
            "status": "empty",
            "message": "Record 3–4 drops to build a consensus depth estimate.",
        }

    valid = [t for t in trials if t["result"].get("depth_m") is not None]
    if not valid:
        return {
            "total_trials": total,
            "valid_trials": 0,
            "agreeing_trials": 0,
            "consensus_depth_m": None,
            "mean_depth_m": None,
            "std_depth_m": None,
            "spread_pct": None,
            "multi_confidence": 0.0,
            "status": "no_valid_estimates",
            "message": f"0 of {total} drops produced a valid echo estimate.",
        }

    depths = np.array([float(t["result"]["depth_m"]) for t in valid], dtype=float)
    median_all = float(np.median(depths))
    mean_all = float(np.mean(depths))
    std_all = float(np.std(depths, ddof=0))
    spread_all_pct = 100.0 * (float(np.max(depths) - np.min(depths)) / max(median_all, 1e-6))

    agreeing = [
        t
        for t in valid
        if abs(float(t["result"]["depth_m"]) - median_all) / max(median_all, 1e-6) <= agreement_tol_frac
    ]
    if not agreeing:
        agreeing = valid

    agree_depths = np.array([float(t["result"]["depth_m"]) for t in agreeing], dtype=float)
    agree_confs = np.array([float(t["result"].get("confidence", 0.0)) for t in agreeing], dtype=float)
    consensus_depth = float(np.median(agree_depths))
    base_conf = float(np.mean(agree_confs))

    if len(valid) == 1:
        multi_conf = round(float(np.clip(base_conf * 0.70, 0.0, 1.0)), 4)
        status = "single_trial"
        msg = f"1/{total} valid drop recorded. Perform {max(1, target_trials - total)} more test(s) to confirm."
    else:
        agree_ratio = len(agreeing) / total
        combined = 1.0 - (1.0 - base_conf) ** min(len(agreeing), max(2, target_trials))
        consistency = float(np.clip(1.0 - spread_all_pct / 20.0, 0.25, 1.0))
        multi_conf = round(float(np.clip(combined * agree_ratio * consistency, 0.0, 1.0)), 4)
        if len(agreeing) >= 2 and spread_all_pct <= 5.0:
            status = "consistent"
            msg = f"{len(agreeing)}/{total} drops agree within {spread_all_pct:.1f}% spread."
        elif len(agreeing) >= 2:
            status = "partial_agreement"
            msg = f"{len(agreeing)}/{total} drops cluster near {consensus_depth:.2f} m (overall spread {spread_all_pct:.1f}%)."
        else:
            status = "disagree"
            msg = f"Drops disagree widely ({spread_all_pct:.1f}% spread); repeat drops carefully."

    return {
        "total_trials": total,
        "valid_trials": len(valid),
        "agreeing_trials": len(agreeing),
        "consensus_depth_m": round(consensus_depth, 3),
        "mean_depth_m": round(mean_all, 3),
        "std_depth_m": round(std_all, 3),
        "spread_pct": round(spread_all_pct, 2),
        "multi_confidence": multi_conf,
        "status": status,
        "message": msg,
    }
