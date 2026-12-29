"""End-to-end analysis, diagnostics, and command-line interface."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import Event
from .confidence import score
from .depth import depth_from_delay, depth_from_freefall, speed_of_sound
from .detect_ml import detect_events_with_info as ml_detect_with_info
from .detect_threshold import detect_events_with_info as threshold_detect_with_info
from .echo import (
    ECHO_CONFIG,
    estimate_delay_with_status,
    estimate_shallow_cepstrum_delay,
    validate_echo_events_with_diagnostics,
)
from .io import load_meta, load_wav
from .preprocess import preprocess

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
    max_delay: float | None,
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
    if raw_echo_count > 0 and delay < min_delay:
        return (
            f"Candidate echo delay ({delay:.3f} s) is below the minimum supported "
            f"depth of {ECHO_CONFIG.min_depth_m:.2f} m (min delay {min_delay:.6f} s)."
        )
    return "Splash was detected, but post-splash peaks failed echo correlation/periodicity validation."


def _gap_is_quiet(
    filtered: np.ndarray,
    sr: int,
    t_start_s: float,
    t_end_s: float,
    ref_rms: float,
) -> bool:
    """Return True when the mid-interval between tap and splash is quiet free-fall air."""
    lo_s = t_start_s + 0.03
    hi_s = t_end_s - 0.02
    if hi_s - lo_s < 0.04 or sr <= 0:
        return True
    i0 = max(0, int(round((lo_s + 0.25 * (hi_s - lo_s)) * sr)))
    i1 = min(filtered.size, int(round((hi_s - 0.25 * (hi_s - lo_s)) * sr)))
    seg = filtered[i0:i1]
    frame = max(16, int(0.02 * sr))
    usable = (seg.size // frame) * frame
    if usable < frame:
        return True
    chunk_rms = np.sqrt(np.mean(seg[:usable].reshape(-1, frame) ** 2, axis=1))
    return float(np.median(chunk_rms)) < 0.35 * max(ref_rms, 1e-6)


def detect_acoustic_tap_and_splash(
    audio: np.ndarray,
    sr: int,
    min_t_s: float = 0.45,
    max_fall_s: float = 4.6,
) -> tuple[float, float] | None:
    """Identify (tap_release_t_s, splash_t_s) inside a single recording for zero-lag drop ToF."""
    signal_arr = np.asarray(audio, dtype=np.float32)
    if signal_arr.ndim == 2:
        signal_arr = signal_arr.mean(axis=1)
    signal_arr = np.clip(signal_arr.reshape(-1), -1.0, 1.0)
    if sr <= 0 or signal_arr.size < int(round((min_t_s + 0.175) * sr)):
        return None

    _, info = threshold_detect_with_info(signal_arr, sr, min_splash_t_s=min_t_s)
    cands = [
        c
        for c in info.get("raw_candidates", [])
        if c.get("role") != "pre_arm" and float(c["t_s"]) >= min_t_s
    ]
    if not cands:
        return None

    c_loud = max(cands, key=lambda c: float(c["residual_rms"]))
    loud_t = float(c_loud["t_s"])
    loud_rms = float(c_loud["residual_rms"])

    pre_taps = [
        c
        for c in cands
        if min_t_s <= float(c["t_s"]) <= loud_t - 0.175
        and float(c["t_s"]) >= loud_t - max_fall_s
        and float(c["residual_rms"]) >= max(0.025, 0.08 * loud_rms)
    ]
    if len(pre_taps) > 8:
        return None
    if pre_taps:
        best_tap = max(pre_taps, key=lambda c: float(c["residual_rms"]))
        return float(best_tap["t_s"]), loud_t

    post_splashes = [
        c
        for c in cands
        if loud_t + 0.175 <= float(c["t_s"]) <= loud_t + max_fall_s
        and float(c["residual_rms"]) >= max(0.04, 0.25 * loud_rms)
    ]
    if post_splashes:
        best_post = max(post_splashes, key=lambda c: float(c["residual_rms"]))
        post_t = float(best_post["t_s"])
        post_rms = float(best_post["residual_rms"])
        filt = preprocess(signal_arr, sr, (100, min(7000, sr * 0.45)))
        if _gap_is_quiet(filt, sr, loud_t, post_t, min(loud_rms, post_rms)):
            return loud_t, post_t

    _, low_info = threshold_detect_with_info(
        signal_arr, sr, min_splash_t_s=min_t_s, threshold_floor=0.015
    )
    soft_pre = [
        c
        for c in low_info.get("raw_candidates", [])
        if c.get("role") != "pre_arm"
        and min_t_s <= float(c["t_s"]) <= loud_t - 0.175
        and float(c["t_s"]) >= loud_t - 2.5
        and float(c["residual_rms"]) >= 0.015
    ]
    if 0 < len(soft_pre) <= 8:
        best_tap = max(soft_pre, key=lambda c: float(c["residual_rms"]))
        return float(best_tap["t_s"]), loud_t
    return None


def _event_snr_db(audio: np.ndarray, sr: int, splash_t_s: float | None) -> float:
    """Estimate event SNR against the pre-splash noise bed, not whole-clip transients."""
    if splash_t_s is None or sr <= 0:
        return 0.0
    splash_i = int(round(splash_t_s * sr))
    event_end = min(audio.size, splash_i + int(0.30 * sr))
    event = audio[max(0, splash_i):event_end]
    pre = audio[:max(0, splash_i)]
    if event.size < max(16, int(0.05 * sr)) or pre.size < int(0.10 * sr):
        return 0.0
    frame = max(1, int(0.10 * sr))
    usable = (pre.size // frame) * frame
    if usable < frame:
        noise_rms = float(np.sqrt(np.mean(pre * pre)))
    else:
        frame_rms = np.sqrt(np.mean(pre[:usable].reshape(-1, frame) ** 2, axis=1))
        # Median ignores a brief handling bump while preserving the ambient noise floor.
        noise_rms = float(np.median(frame_rms))
    event_rms = float(np.sqrt(np.mean(event * event)))
    return float(20.0 * np.log10(max(event_rms, 1e-12) / max(noise_rms, 1e-12)))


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

    release_t_s = meta.get("drop_release_t_s")
    if release_t_s is None and meta.get("release_mode") == "acoustic_tap":
        pair = detect_acoustic_tap_and_splash(
            signal_arr, sr, min_t_s=float(meta.get("tap_guard_s", 0.45))
        )
        if pair is not None:
            release_t_s = pair[0]
    min_splash_t_s = float(release_t_s) + 0.10 if release_t_s is not None else None

    if detector == "threshold":
        events, detect_info = threshold_detect_with_info(signal_arr, sr, min_splash_t_s=min_splash_t_s)
    else:
        events, detect_info = ml_detect_with_info(
            signal_arr, sr, model_path or DEFAULT_MODEL_PATH, min_splash_t_s=min_splash_t_s
        )
    raw_temp_c = meta.get("temp_c")
    no_temp = raw_temp_c is None
    temp_c = 20.0 if no_temp else float(raw_temp_c)
    c_mps = speed_of_sound(temp_c)
    min_delay = 2 * ECHO_CONFIG.min_depth_m / c_mps
    max_delay = None

    raw_cands = detect_info.get("raw_candidates", [])
    loud_cand_count = sum(
        1
        for c in raw_cands
        if c.get("role") != "pre_arm" and float(c.get("strength", 0.0)) >= 0.25
    )
    active_start_s = min_splash_t_s if min_splash_t_s is not None else 0.0
    duration_s = max(1.0, (signal_arr.size / sr) - active_start_s) if sr > 0 else 10.0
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

    cepstrum_recovered = False
    if splashes and not excessive:
        if raw_echo_count == 0:
            cep_res = estimate_shallow_cepstrum_delay(signal_arr, sr, splashes[0].t_s, temp_c)
            if cep_res is not None:
                delay, quality, periodic_quality = cep_res
                cepstrum_recovered = True
                validated = [
                    Event("echo", round(splashes[0].t_s + k * delay, 6), round(float(quality), 4))
                    for k in (1, 2, 3)
                    if splashes[0].t_s + k * delay < signal_arr.size / sr - 0.02
                ]
                raw_echo_count = len(validated)
                coarse_timing = False
        elif len(validated) == 1 and delay >= 2.0 * 3.0 / c_mps:
            # Check whether a single detected echo is a 2x/3x harmonic of a splash-overlapping fundamental.
            cep_res = estimate_shallow_cepstrum_delay(signal_arr, sr, splashes[0].t_s, temp_c)
            if cep_res is not None:
                cep_delay, cep_qual, cep_exc = cep_res
                ratio = delay / max(cep_delay, 1e-6)
                nearest = round(ratio)
                if 2 <= nearest <= 4 and abs(ratio - nearest) <= 0.12:
                    delay = cep_delay
                    quality = max(quality, cep_qual)
                    periodic_quality = max(periodic_quality, cep_exc)
                    cepstrum_recovered = True
                    coarse_timing = False

    freefall_depth = None
    freefall_time_s = None
    if splashes and release_t_s is not None:
        fall_time_s = float(splashes[0].t_s) - float(release_t_s)
        if fall_time_s > 0:
            freefall_time_s = fall_time_s
            candidate_depth = depth_from_freefall(fall_time_s, temp_c)
            if fall_time_s >= 0.175 or candidate_depth >= ECHO_CONFIG.min_depth_m:
                freefall_depth = candidate_depth

    echo_timing_valid = bool(splashes) and raw_echo_count > 0 and delay >= min_delay
    timing_valid = echo_timing_valid

    if timing_valid and freefall_depth is not None and freefall_depth < 3.0:
        cand_echo_depth = depth_from_delay(float(delay), temp_c)
        if (cepstrum_recovered and freefall_depth < 2.0) or (
            cand_echo_depth > max(3.0, 3.0 * freefall_depth) and (raw_echo_count < 2 or quality < 0.70)
        ):
            # Prefer direct armed free-fall timing over indirect splash-tail cepstrum or stray wall clicks in shallow buckets.
            timing_valid = False

    if not timing_valid:
        depth: float | None = None
        delay_out: float | None = None
        echo_count = 0
        used_events = splashes[:1]
        if freefall_depth is not None:
            depth = freefall_depth
            flags.append("freefall_only")
            failure_reason = None
        elif raw_echo_count > 0:
            flags.append("below_minimum")
            for row in echo_diag:
                if row["accepted"]:
                    row["accepted"] = False
                    row["rejection_reasons"].append(
                        f"delay_below_minimum ({delay:.6f}s < {min_delay:.6f}s)"
                    )
        else:
            flags.append("no_echo")
        coarse_timing = False
        if freefall_depth is None:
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
        if cepstrum_recovered:
            flags.append("cepstral_shallow")
        failure_reason = None

    snr_db = _event_snr_db(signal_arr, sr, splashes[0].t_s if splashes else None)

    if echo_count == 0 and freefall_depth is not None and not timing_valid:
        confidence = 0.65 if not no_temp else 0.50
        if excessive:
            confidence = min(confidence, 0.30)
    elif echo_count == 0:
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

    if echo_count == 1 and confidence < 0.40 and quality < 0.70:
        if freefall_depth is not None:
            depth = freefall_depth
            delay_out = None
            echo_count = 0
            used_events = splashes[:1]
            flags.append("freefall_only")
            failure_reason = None
            confidence = 0.65 if not no_temp else 0.50
        else:
            depth = None
            delay_out = None
            flags.append("unreliable_echo")
            failure_reason = "A weak single echo was detected, but it was not reliable enough to report a depth. Improve the reflection path and repeat."

    use_freefall = freefall_depth is not None and not timing_valid and depth is not None
    flags = list(dict.fromkeys(flags))
    result = {
        "id": meta.get("id", default_id),
        "detector": detector,
        "depth_m": depth,
        "delay_s": delay_out,
        "c_mps": c_mps,
        "confidence": float(confidence),
        "echo_count": int(echo_count),
        "method": "freefall" if use_freefall else "echo",
        "freefall_depth_m": freefall_depth if use_freefall else None,
        "flags": flags,
    }

    echo_by_time = {row["t_s"]: row for row in echo_diag}
    candidate_table: list[dict[str, Any]] = []
    for raw_ev in detect_info["raw_candidates"]:
        t_s = raw_ev["t_s"]
        if raw_ev["role"] in {"pre_splash", "pre_arm"}:
            reason = (
                "before_armed_release_trigger"
                if raw_ev["role"] == "pre_arm"
                else "before_strongest_splash"
            )
            candidate_table.append(
                {
                    **raw_ev,
                    "candidate_delay_s": None,
                    "status": "rejected",
                    "rejection_reasons": [reason],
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
            "max_depth_m": None,
            "min_delay_s": round(min_delay, 6),
            "max_delay_s": None,
            "formula": (
                "T = sqrt(2d/g) + d/c_mps; solve for d"
                if use_freefall
                else "d = c_mps * delay_s / 2"
            ),
            "drop_release_t_s": float(release_t_s) if release_t_s is not None else None,
            "freefall_time_s": round(float(freefall_time_s), 6) if freefall_time_s is not None else None,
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
