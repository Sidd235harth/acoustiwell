"""End-to-end analysis, diagnostics, and command-line interface."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import Event
from .confidence import score
from .depth import depth_from_delay, speed_of_sound
from .detect_ml import detect_events_with_info as ml_detect_with_info
from .detect_threshold import detect_events_with_info as threshold_detect_with_info
from .echo import (
    ECHO_CONFIG,
    MAX_DEPTH_M,
    estimate_delay_with_status,
    validate_echo_events_with_diagnostics,
)
from .io import load_meta, load_wav

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "rf_detector.joblib"


def _used_echoes_for_delay(
    splash: Event,
    validated: list[Event],
    delay: float,
    match_strength: float,
) -> tuple[list[Event], set[float]]:
    """Keep validated echoes consistent with k * delay and synthesize recovered harmonic 1 if missing."""
    used: list[Event] = []
    rejected_times: set[float] = set()
    for ev in validated:
        rel = ev.t_s - splash.t_s
        harmonic = max(1, round(rel / delay))
        tol = max(
            ECHO_CONFIG.spacing_tolerance_s,
            ECHO_CONFIG.spacing_tolerance_fraction * delay * min(harmonic, 3),
        )
        if harmonic <= 6 and abs(rel - harmonic * delay) <= tol:
            used.append(ev)
        else:
            rejected_times.add(round(float(ev.t_s), 6))

    first_tol = max(ECHO_CONFIG.spacing_tolerance_s, ECHO_CONFIG.spacing_tolerance_fraction * delay)
    if used and not any(abs((ev.t_s - splash.t_s) - delay) <= first_tol for ev in used):
        recovered = Event("echo", round(splash.t_s + delay, 6), min(1.0, max(0.0, float(match_strength))))
        used = [recovered, *used]
    return used, rejected_times


def _build_failure_reason(
    events: list[Event],
    excessive: bool,
    candidate_diag: list[dict[str, Any]],
    delay: float,
    raw_echo_count: int,
    min_delay: float,
    max_delay: float,
    c_mps: float,
    total_cand_count: int | None = None,
) -> str:
    if not events:
        return "No signal events crossed the adaptive detection threshold."
    if excessive:
        peak_count = max(len(events), total_cand_count or 0)
        return (
            f"Too many transient peaks ({peak_count} in recording); "
            "signal resembles continuous speech/chatter or heavy noise rather than a clean drop."
        )
    if not candidate_diag:
        return "Splash was detected, but no candidate echo peaks crossed the adaptive threshold afterward."
    if raw_echo_count > 0 and delay > max_delay:
        est = speed_of_sound((c_mps - 331.3) / 0.606) * delay / 2.0
        return (
            f"Candidate echo delay ({delay:.3f} s, ~{est:.1f} m) exceeds the maximum supported "
            f"depth of {MAX_DEPTH_M:.0f} m (max delay {max_delay:.3f} s)."
        )
    if raw_echo_count > 0 and delay < min_delay:
        return (
            f"Candidate echo delay ({delay:.3f} s) is below the minimum supported "
            f"depth of {ECHO_CONFIG.min_depth_m:.0f} m (min delay {min_delay:.3f} s)."
        )
    return "Splash was detected, but post-splash peaks failed echo correlation/periodicity validation."


def analyze_detailed(
    audio: np.ndarray,
    sr: int,
    meta: dict,
    detector: str = "threshold",
    default_id: str = "upload",
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Analyze audio and return contract result, waveform events used, and diagnostics."""
    if detector not in {"threshold", "ml"}:
        raise ValueError(f"Unsupported detector {detector!r}; expected 'threshold' or 'ml'")

    signal_arr = np.asarray(audio, dtype=np.float32)
    if signal_arr.ndim == 2:
        signal_arr = signal_arr.mean(axis=1)
    signal_arr = np.clip(signal_arr.reshape(-1), -1.0, 1.0)

    if detector == "threshold":
        events, detect_info = threshold_detect_with_info(signal_arr, sr)
    else:
        events, detect_info = ml_detect_with_info(signal_arr, sr, model_path or DEFAULT_MODEL_PATH)
    raw_temp_c = meta.get("temp_c")
    no_temp = raw_temp_c is None
    temp_c = 20.0 if no_temp else float(raw_temp_c)
    c_mps = speed_of_sound(temp_c)
    min_delay = 2 * ECHO_CONFIG.min_depth_m / c_mps
    max_delay = 2 * ECHO_CONFIG.max_depth_m / c_mps

    raw_cands = detect_info.get("raw_candidates", [])
    loud_cand_count = sum(1 for c in raw_cands if float(c.get("strength", 0.0)) >= 0.25)
    duration_s = max(1.0, signal_arr.size / sr) if sr > 0 else 10.0
    max_total_allowed = max(14, int(round(6.0 * duration_s)))
    total_excessive = loud_cand_count > max_total_allowed

    splashes = [event for event in events if event.type == "splash"]
    validated, excessive, echo_diag = validate_echo_events_with_diagnostics(signal_arr, sr, events, temp_c)
    if total_excessive:
        validated = []
        excessive = True
    candidate_events = splashes[:1] + validated
    delay, raw_echo_count, quality, coarse_timing, periodic_quality = estimate_delay_with_status(
        signal_arr, sr, candidate_events, temp_c
    )

    flags: list[str] = []
    if no_temp:
        flags.append("no_temp")
    if excessive:
        flags.append("low_snr")

    timing_valid = bool(splashes) and raw_echo_count > 0 and min_delay <= delay <= max_delay
    if not timing_valid:
        depth: float | None = None
        delay_out: float | None = None
        echo_count = 0
        used_events = splashes[:1]
        if raw_echo_count > 0:
            flags.append("out_of_range")
            for row in echo_diag:
                if row["accepted"]:
                    row["accepted"] = False
                    row["rejection_reasons"].append(
                        f"delay_out_of_range ({delay:.3f}s not in [{min_delay:.3f}s, {max_delay:.3f}s])"
                    )
        else:
            flags.append("no_echo")
        coarse_timing = False
        failure_reason: str | None = _build_failure_reason(
            events,
            excessive,
            echo_diag,
            delay,
            raw_echo_count,
            min_delay,
            max_delay,
            c_mps,
            total_cand_count=loud_cand_count if total_excessive else len(events),
        )
    else:
        used_echoes, unaligned = _used_echoes_for_delay(splashes[0], validated, delay, quality)
        if not used_echoes:
            used_echoes = validated
        for row in echo_diag:
            if row["t_s"] in unaligned:
                row["accepted"] = False
                row["rejection_reasons"].append("not_aligned_with_estimated_delay")
        used_events = splashes[:1] + used_echoes
        echo_count = len(used_echoes)
        delay_out = float(delay)
        depth = depth_from_delay(delay_out, temp_c)
        if echo_count == 1:
            flags.append("single_echo")
        if coarse_timing:
            flags.append("coarse_timing")
        failure_reason = None

    noise = signal_arr - np.convolve(
        signal_arr, np.ones(max(3, int(0.01 * sr))) / max(3, int(0.01 * sr)), mode="same"
    )
    signal_rms = float(np.sqrt(np.mean(signal_arr * signal_arr)))
    noise_rms = float(np.sqrt(np.mean(noise * noise)))
    snr_db = 20 * np.log10(max(signal_rms, 1e-12) / max(noise_rms, 1e-12))

    if echo_count == 0:
        confidence = 0.0
    else:
        confidence = score(quality, echo_count, snr_db, 0.0, 1.0 if used_events else 0.0)
        if excessive:
            confidence = min(confidence, 0.30)
        if echo_count == 1:
            confidence = min(confidence, 0.50)
        if coarse_timing:
            confidence *= 0.7
        if periodic_quality < ECHO_CONFIG.periodic_noise_margin:
            confidence = min(confidence, 0.30)
            flags.append("low_snr")
        if no_temp:
            confidence = min(confidence, 0.50)

    flags = list(dict.fromkeys(flags))
    result = {
        "id": meta.get("id", default_id),
        "detector": detector,
        "depth_m": depth,
        "delay_s": delay_out,
        "c_mps": c_mps,
        "confidence": float(confidence),
        "echo_count": int(echo_count),
        "method": "echo",
        "freefall_depth_m": None,
        "flags": flags,
    }

    echo_by_time = {row["t_s"]: row for row in echo_diag}
    candidate_table: list[dict[str, Any]] = []
    for raw_ev in detect_info["raw_candidates"]:
        t_s = raw_ev["t_s"]
        if raw_ev["role"] == "pre_splash":
            candidate_table.append(
                {
                    **raw_ev,
                    "candidate_delay_s": None,
                    "status": "rejected",
                    "rejection_reasons": ["before_strongest_splash"],
                }
            )
        elif raw_ev["role"] == "splash":
            candidate_table.append(
                {
                    **raw_ev,
                    "candidate_delay_s": 0.0,
                    "status": "used_as_splash",
                    "rejection_reasons": [],
                }
            )
        else:
            eval_row = echo_by_time.get(t_s, {})
            accepted = bool(eval_row.get("accepted", False))
            candidate_table.append(
                {
                    **raw_ev,
                    "candidate_delay_s": eval_row.get("delay_s"),
                    "correlation": eval_row.get("correlation"),
                    "contrast": eval_row.get("contrast"),
                    "env_correlation": eval_row.get("env_correlation"),
                    "env_contrast": eval_row.get("env_contrast"),
                    "periodic_excess": eval_row.get("periodic_excess"),
                    "status": "used_for_estimation" if accepted else "rejected",
                    "rejection_reasons": eval_row.get("rejection_reasons", []),
                }
            )

    diagnostics = {
        "status": "ok" if depth is not None else "no_estimate",
        "failure_reason": failure_reason,
        "signal_and_thresholds": {
            key: value for key, value in detect_info.items() if key != "raw_candidates"
        },
        "candidates": candidate_table,
        "depth_inputs": {
            "temp_c": temp_c,
            "temp_source": "fallback_default_20C" if no_temp else "metadata",
            "c_mps": round(c_mps, 3),
            "splash_t_s": round(float(splashes[0].t_s), 6) if splashes else None,
            "first_echo_t_s": (
                round(float(splashes[0].t_s + delay_out), 6)
                if splashes and delay_out is not None
                else None
            ),
            "delay_s": round(float(delay_out), 6) if delay_out is not None else None,
            "min_depth_m": ECHO_CONFIG.min_depth_m,
            "max_depth_m": MAX_DEPTH_M,
            "min_delay_s": round(min_delay, 6),
            "max_delay_s": round(max_delay, 6),
            "formula": "d = c_mps * delay_s / 2",
            "estimated_depth_m": round(float(depth), 4) if depth is not None else None,
        },
    }

    return {
        "result": result,
        "events": [{"type": e.type, "t_s": e.t_s, "strength": e.strength} for e in used_events],
        "diagnostics": diagnostics,
    }


def analyze_signal(
    audio: np.ndarray,
    sr: int,
    meta: dict,
    detector: str = "threshold",
    default_id: str = "upload",
    model_path: str | Path | None = None,
) -> dict:
    """Analyze an in-memory audio array and return the contract-v1 Result dictionary."""
    return analyze_detailed(
        audio, sr, meta, detector=detector, default_id=default_id, model_path=model_path
    )["result"]


def analyze(wav_path, meta_path, detector="threshold") -> dict:
    audio, sr = load_wav(wav_path)
    meta = load_meta(meta_path)
    return analyze_signal(audio, sr, meta, detector=detector, default_id=Path(wav_path).stem)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate borewell depth from a WAV recording")
    parser.add_argument("wav")
    parser.add_argument("meta_json")
    parser.add_argument("--detector", default="threshold", choices=("threshold", "ml"))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Path to trained ML model bundle")
    parser.add_argument("--diagnostics", action="store_true", help="Include events and diagnostic details")
    args = parser.parse_args()
    audio, sr = load_wav(args.wav)
    meta = load_meta(args.meta_json)
    model_arg = args.model if args.detector == "ml" else None
    if args.diagnostics:
        print(json.dumps(analyze_detailed(audio, sr, meta, args.detector, Path(args.wav).stem, model_arg), indent=2))
    else:
        print(json.dumps(analyze_signal(audio, sr, meta, args.detector, Path(args.wav).stem, model_arg), indent=2))


if __name__ == "__main__":
    main()
