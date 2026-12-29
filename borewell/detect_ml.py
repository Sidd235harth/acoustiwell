"""ML-based frame event detector using trained scikit-learn model bundles."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.signal import find_peaks, resample_poly

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier

from . import Event
from .features import HOP, SR, WIN, frame_times, mfcc_flux_features, prepare


class RandomForestEnsemble(BaseEstimator, ClassifierMixin):
    """Bootstrap-bagged DecisionTreeClassifier ensemble matching RandomForest balanced_subsample."""

    def __init__(
        self,
        n_estimators: int = 120,
        max_depth: int = 18,
        min_samples_leaf: int = 2,
        max_features: str | float = "sqrt",
        class_weight: str | dict | None = "balanced",
        random_state: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForestEnsemble:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)
        rng = np.random.default_rng(self.random_state)
        n = X_arr.shape[0]
        self.estimators_: list[DecisionTreeClassifier] = []
        for idx in range(self.n_estimators):
            sample_idx = rng.integers(0, n, size=n)
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                class_weight=self.class_weight,
                random_state=int(self.random_state) + idx,
            )
            tree.fit(X_arr[sample_idx], y_arr[sample_idx])
            self.estimators_.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        total = np.zeros((X_arr.shape[0], len(self.classes_)), dtype=np.float64)
        for tree in self.estimators_:
            probs = tree.predict_proba(X_arr)
            if probs.shape[1] == len(self.classes_) and np.array_equal(tree.classes_, self.classes_):
                total += probs
            else:
                for col, cls in enumerate(tree.classes_):
                    target_col = int(np.searchsorted(self.classes_, cls))
                    total[:, target_col] += probs[:, col]
        return total / max(1, len(self.estimators_))

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


def load_model_bundle(model_path: str | Path) -> dict[str, Any]:
    """Load a trained ML detector bundle from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"ML model file not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Invalid ML model bundle at {path}")
    return bundle


def _to_mono_16k(x: np.ndarray, sr: int) -> np.ndarray:
    """Convert mono/stereo array to mono float32 at 16 kHz."""
    if sr <= 0:
        raise ValueError("Sample rate must be positive")
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    arr = arr.reshape(-1)
    if sr == SR:
        return arr
    divisor = math.gcd(int(sr), SR)
    up = SR // divisor
    down = int(sr) // divisor
    return resample_poly(arr, up, down).astype(np.float32)


def _refine_peak_time(
    prepared_audio: np.ndarray,
    center_t_s: float,
    min_t_s: float = 0.0,
    radius_s: float = 0.032,
    frame_ms: float = 2.0,
) -> float:
    """Refine a 16 ms frame timestamp to the nearest 2 ms bandpass RMS energy peak."""
    step = max(8, int(frame_ms * SR / 1000))
    lo = max(int(round(min_t_s * SR)), int(round((center_t_s - radius_s) * SR)))
    hi = min(prepared_audio.size, int(round((center_t_s + radius_s) * SR)))
    if hi - lo < step:
        return round(float(max(min_t_s, center_t_s)), 6)
    seg = prepared_audio[lo:hi]
    usable = (seg.size // step) * step
    if usable == 0:
        return round(float(max(min_t_s, center_t_s)), 6)
    rms = np.sqrt(np.mean(seg[:usable].reshape(-1, step) ** 2, axis=1))
    best_bin = int(np.argmax(rms))
    sample_idx = lo + best_bin * step
    return round(float(sample_idx / SR), 6)


def cache_event_probabilities(x: np.ndarray, sr: int, model: RandomForestEnsemble) -> dict[str, Any]:
    """Prepare one recording and cache its frame probabilities for threshold sweeps."""
    audio_16k = _to_mono_16k(x, sr)
    prepared = prepare(audio_16k, SR)
    feats = mfcc_flux_features(prepared, SR)
    return {
        "audio_16k": audio_16k,
        "prepared": prepared,
        "times": frame_times(len(feats), SR, win=WIN, hop=HOP),
        "probs": model.predict_proba(feats) if len(feats) else np.empty((0, len(model.classes_))),
    }


def detect_events_from_bundle(
    x: np.ndarray,
    sr: int,
    bundle: dict[str, Any],
    *,
    cache: dict[str, Any] | None = None,
    min_splash_t_s: float | None = None,
) -> tuple[list[Event], dict[str, Any]]:
    """Run ML frame classification using an already-loaded model bundle and return events + info."""
    audio_16k = _to_mono_16k(x, sr) if cache is None else cache["audio_16k"]
    raw_peak = float(np.max(np.abs(audio_16k))) if audio_16k.size else 0.0
    raw_rms = float(np.sqrt(np.mean(audio_16k * audio_16k))) if audio_16k.size else 0.0
    splash_threshold = float(bundle.get("splash_threshold", 0.35))
    echo_threshold = float(bundle.get("echo_threshold", 0.30))
    min_gap_s = float(bundle.get("min_gap_s", 0.025))

    info: dict[str, Any] = {
        "sample_rate_hz": int(sr),
        "duration_s": round(audio_16k.size / SR, 4),
        "raw_peak_amplitude": round(raw_peak, 6),
        "raw_rms_dbfs": round(20.0 * float(np.log10(max(raw_rms, 1e-9))), 2),
        "filtered_peak_amplitude": 0.0,
        "bandpass_hz": [100.0, 7000.0],
        "frame_ms": round(1000.0 * HOP / SR, 2),
        "min_gap_ms": round(min_gap_s * 1000.0, 2),
        "threshold_floor": echo_threshold,
        "baseline_median": 0.0,
        "mad": 0.0,
        "adaptive_threshold": echo_threshold,
        "splash_threshold": splash_threshold,
        "echo_threshold": echo_threshold,
        "raw_candidates": [],
    }
    if audio_16k.size < max(16, WIN) or raw_peak <= 1e-8:
        return [], info

    prepared = prepare(audio_16k, SR) if cache is None else cache["prepared"]
    info["filtered_peak_amplitude"] = round(float(np.max(np.abs(prepared))), 6)
    if cache is None:
        feats = mfcc_flux_features(prepared, SR)
        if not len(feats):
            return [], info
        times = frame_times(len(feats), SR, win=WIN, hop=HOP)
        probs = bundle["model"].predict_proba(feats)
    else:
        times = cache["times"]
        probs = cache["probs"]
    classes = list(bundle["model"].classes_)
    splash_col = classes.index(1) if 1 in classes else None
    echo_col = classes.index(2) if 2 in classes else None
    if splash_col is None:
        return [], info

    p_splash = probs[:, splash_col]
    p_echo = probs[:, echo_col] if echo_col is not None else np.zeros(len(probs), dtype=np.float32)
    time_offset_s = float(bundle.get("splash_time_offset_s", 0.0))
    if min_splash_t_s is not None:
        valid_mask = times >= (float(min_splash_t_s) - 0.032)
        if not np.any(valid_mask):
            return [], info
        masked_splash = np.where(valid_mask, p_splash, -1.0)
        splash_frame = int(np.argmax(masked_splash))
    else:
        splash_frame = int(np.argmax(p_splash))
    splash_prob = float(p_splash[splash_frame])
    if splash_prob < splash_threshold:
        return [], info

    min_t = float(min_splash_t_s) if min_splash_t_s is not None else 0.0
    t_splash = max(min_t, _refine_peak_time(prepared, float(times[splash_frame]), min_t_s=min_t) - time_offset_s)
    events: list[Event] = [Event("splash", t_splash, min(1.0, splash_prob))]
    raw_candidates: list[dict[str, Any]] = [
        {
            "role": "splash",
            "t_s": round(float(t_splash), 6),
            "residual_rms": round(splash_prob, 4),
            "strength": round(min(1.0, splash_prob), 4),
        }
    ]

    min_frame_dist = max(1, int(round(min_gap_s / (HOP / SR))))
    peak_indices, _ = find_peaks(p_echo, height=echo_threshold, distance=min_frame_dist)
    last_t = t_splash
    for idx in peak_indices:
        frame_t = float(times[idx])
        if frame_t <= t_splash + min_gap_s:
            continue
        t_echo = _refine_peak_time(prepared, frame_t, min_t_s=t_splash + min_gap_s)
        if t_echo <= last_t + 0.016:
            continue
        prob = min(1.0, float(p_echo[idx]))
        events.append(Event("echo", t_echo, prob))
        raw_candidates.append(
            {
                "role": "echo_candidate",
                "t_s": round(float(t_echo), 6),
                "residual_rms": round(prob, 4),
                "strength": round(prob, 4),
            }
        )
        last_t = t_echo

    info["raw_candidates"] = raw_candidates
    return events, info


def detect_events_with_info(
    x: np.ndarray,
    sr: int,
    model_path: str | Path,
    *,
    min_splash_t_s: float | None = None,
) -> tuple[list[Event], dict[str, Any]]:
    """Load model_path and return ML detected events plus diagnostic metadata."""
    bundle = load_model_bundle(model_path)
    return detect_events_from_bundle(x, sr, bundle, min_splash_t_s=min_splash_t_s)


def detect_events(x: np.ndarray, sr: int, model_path: str) -> list[Event]:
    """Detect splash and candidate echo events using a trained ML model (contract signature)."""
    events, _ = detect_events_with_info(x, sr, model_path)
    return events
