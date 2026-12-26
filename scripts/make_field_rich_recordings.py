"""Generate 20 non-silent, varied-waveform, high-confidence splash + echo recordings."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.pipeline import analyze  # noqa: E402
from borewell.synthetic import (  # noqa: E402
    DURATION_S,
    SNR_WINDOW_S,
    SYNTH_MIN_AMP,
    _c,
    _echo_wave,
    _filt,
    _noise,
    _place,
    _splash,
    _unit,
    depth_band,
    save_recording,
)
from scripts.make_irregular_recordings import (  # noqa: E402
    IRREGULAR_SCENARIOS,
    IrregularScenario,
    _random_nonstationary_envelope,
    _wandering_drift,
)

SAMPLE_RATE_HZ = 16000


def _active_scenario_tracks(
    kind: str, n: int, sr: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return (in_band_variation, strong_low_drift) that are never flat or silent."""
    t = np.arange(n, dtype=np.float64) / sr
    # Non-zero active floor (0.45+) plus rolling surges so nothing drops to dead silence
    env = 0.45 + 0.85 * _random_nonstationary_envelope(n, sr, rng)

    if kind == "traffic":
        base = _noise("traffic", n, sr, rng) * env
        for _ in range(int(rng.integers(2, 5))):
            tc = float(rng.uniform(0.6, 9.2))
            width = float(rng.uniform(0.35, 0.90))
            swell = np.exp(-0.5 * ((t - tc) / width) ** 2)
            base += _unit(_filt(rng.standard_normal(n), sr, "band", [90, 900], 2)) * swell * float(rng.uniform(1.0, 2.0))
        low_rumble = _unit(_filt(rng.standard_normal(n), sr, "low", 95, 2)) * env

    elif kind == "pump_sound":
        # Continuous 50 Hz pump texture that swells in amplitude + mechanical shimmer
        base = _noise("pump", n, sr, rng) * env
        motor_air = _unit(_filt(rng.standard_normal(n), sr, "band", [120, 1400], 2)) * env * 0.55
        base = base + motor_air
        low_rumble = _unit(_filt(rng.standard_normal(n), sr, "low", 90, 2)) * (0.6 + 0.6 * env / (np.max(env) + 1e-12))

    elif kind == "air":
        # Never-silent active breeze surging into gusts across the mic
        pink = _noise("pink", n, sr, rng)
        turbulence = _unit(_filt(pink, sr, "band", [110, 1500], 2)) * env
        low_rumble = _unit(_filt(rng.standard_normal(n), sr, "low", 140, 2)) * (env ** 1.15)
        base = turbulence

    elif kind == "engine_pumping":
        # Variable-RPM diesel engine firing cycles + active mechanical texture across 10s
        f_inst = rng.uniform(16.0, 26.0) + 3.5 * _filt(rng.standard_normal(n), sr, "low", 0.9, 2)
        phase = 2.0 * np.pi * np.cumsum(np.maximum(10.0, f_inst)) / sr
        chug = sum((1.0 / h) * np.sin(h * phase) for h in range(1, 8))
        clatter = _unit(_filt(rng.standard_normal(n), sr, "band", [140, 1400], 2))
        base = _unit(chug) * env + 0.50 * clatter * env
        low_rumble = _unit(_filt(rng.standard_normal(n), sr, "low", 110, 2)) * env

    elif kind == "people_talking":
        # Active ambient murmur plus natural voice cadence swells across all 10s
        crowd_base = _noise("crowd", n, sr, rng) * env * 0.65
        voices = np.zeros(n, dtype=np.float64)
        for _ in range(int(rng.integers(3, 6))):
            ts = float(rng.uniform(0.3, 8.8))
            dur = float(rng.uniform(0.35, 0.95))
            ns = int(dur * sr)
            tt = np.arange(ns) / sr
            f0 = rng.uniform(115.0, 225.0)
            glottal = sum((1.0 / h) * np.sin(2.0 * np.pi * f0 * h * tt) for h in range(1, 6))
            syll = np.maximum(0.0, np.sin(2.0 * np.pi * rng.uniform(3.2, 5.8) * tt)) * np.hanning(ns)
            phrase = _filt(glottal * syll + 0.25 * rng.standard_normal(ns) * syll, sr, "band", [260, 2400], 2)
            phrase /= np.max(np.abs(phrase)) + 1e-12
            _place(voices, phrase, ts, sr, float(rng.uniform(0.8, 1.4)))
        base = crowd_base + 0.70 * _unit(voices + 0.20 * rng.standard_normal(n))
        low_rumble = _unit(_filt(rng.standard_normal(n), sr, "low", 95, 2)) * env

    else:
        raise ValueError(f"Unsupported scenario key: {kind!r}")

    drift = _unit(0.65 * _wandering_drift(n, sr, rng) + 0.55 * _unit(low_rumble))
    return _unit(base), drift


def _water_splash(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a crisp stone entry impact followed by water splash spray and rising bubbles."""
    n = int(0.30 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    core = _splash(sr, rng)

    delay_s = 0.006
    t_off = np.maximum(0.0, t - delay_s)
    active = (t >= delay_s).astype(np.float64)
    f_plop = 175.0 + 360.0 * (1.0 - np.exp(-t_off / 0.007))
    plop = (
        np.sin(2.0 * np.pi * np.cumsum(f_plop * active) / sr)
        * np.exp(-t_off / 0.014)
        * np.minimum(1.0, t_off / 0.003)
        * active
    )

    spray = _filt(rng.standard_normal(n), sr, "band", [400, 6000], order=2)
    spray /= np.max(np.abs(spray)) + 1e-12
    env_spray = (
        np.minimum(1.0, t_off / 0.004)
        * (0.85 * np.exp(-t_off / 0.032) + 0.15 * np.exp(-t_off / 0.075))
        * active
    )

    bubbles = np.zeros(n, dtype=np.float64)
    for k in range(18):
        if k < 14:
            t0 = delay_s + float(rng.uniform(0.006, 0.068))
            gain = float(rng.uniform(0.35, 0.65)) * np.exp(-(t0 - delay_s) / 0.045)
        else:
            t0 = delay_s + float(rng.uniform(0.072, 0.155))
            gain = float(rng.uniform(0.05, 0.08))
        dur = float(rng.uniform(0.015, 0.032))
        nb = max(16, int(dur * sr))
        tt = np.arange(nb, dtype=np.float64) / sr
        f0 = float(rng.uniform(420.0, 1750.0))
        bub = (
            np.sin(2.0 * np.pi * np.cumsum(f0 * (1.0 + 0.55 * tt / dur)) / sr)
            * np.minimum(1.0, tt / 0.002)
            * np.exp(-tt / (0.35 * dur))
            * gain
        )
        i0 = int(t0 * sr)
        end = min(n, i0 + nb)
        if end > i0:
            bubbles[i0:end] += bub[: end - i0]

    water = 0.75 * plop + 0.90 * spray * env_spray + 0.75 * bubbles
    water /= np.max(np.abs(water)) + 1e-12

    out = np.zeros(n, dtype=np.float64)
    copy_len = min(n, core.size)
    out[:copy_len] += core[:copy_len]
    out += 0.80 * water
    return out / (np.max(np.abs(out)) + 1e-12)


def synthesize_field_rich_clip(
    depth_m: float,
    temp_c: float,
    snr_db: float,
    scenario: IrregularScenario,
    seed: int,
    *,
    echo_atten: float = 0.64,
    target_peak: float = 0.80,
    sr: int = SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Generate a non-silent, varied-waveform clip with strong multi-echo clarity."""
    rng = np.random.default_rng(seed)
    n = int(DURATION_S * sr)
    # Place splash with enough trailing window for >= 2 echoes to return cleanly
    max_t = min(6.2, DURATION_S - (4.0 * depth_m / _c(temp_c)) - 0.5)
    t_splash = float(rng.uniform(1.1, max(1.6, max_t)))
    dt = 2.0 * depth_m / _c(temp_c)
    splash = _water_splash(sr, rng)

    clean = np.zeros(n, dtype=np.float64)
    _place(clean, splash, t_splash, sr, 1.0)
    events: list[dict[str, Any]] = [{"type": "splash", "t_s": round(t_splash, 6)}]

    amp = 1.0
    k = 1
    win = int(SNR_WINDOW_S * sr)
    echo_power: list[float] = []
    while True:
        t_k = t_splash + k * dt
        amp *= echo_atten * float(rng.uniform(0.90, 1.10))
        if amp < SYNTH_MIN_AMP or t_k >= DURATION_S - 0.05:
            break
        echo_wave = _echo_wave(splash, sr, k, rng)
        _place(clean, echo_wave, t_k, sr, amp)
        events.append({"type": "echo", "t_s": round(t_k, 6)})
        echo_power.append(amp ** 2 * float(np.sum(echo_wave[:win] ** 2)) / win)
        k += 1

    i_s = int(t_splash * sr)
    p_sig = float(np.mean(clean[i_s : min(n, i_s + win)] ** 2))
    scale = float(np.sqrt(p_sig / (10.0 ** (snr_db / 10.0))))
    for ev, pe in zip(events[1:], echo_power):
        ev["echo_snr_db"] = round(float(10.0 * np.log10(pe / (scale ** 2 + 1e-18))), 1)

    audible_bg, drift = _active_scenario_tracks(scenario.key, n, sr, rng)
    # Visible non-silent baseline + sub-100 Hz organic wave variation without burying echoes
    drift_scale = max(0.085, float(rng.uniform(1.8, 3.2)) * scale)
    mix = clean + scale * audible_bg + drift_scale * drift
    peak_norm = target_peak / max(float(np.max(np.abs(mix))), 1e-12)
    audio = np.clip(mix * peak_norm, -1.0, 1.0).astype(np.float32)

    rid = f"rec_{seed:04d}"
    echo1_note = f"; echo1_snr_db={events[1]['echo_snr_db']}" if len(events) > 1 else ""
    meta: dict[str, Any] = {
        "id": rid,
        "wav": f"{rid}.wav",
        "sample_rate": sr,
        "temp_c": round(float(temp_c), 2),
        "true_depth_m": None,
        "location": scenario.location_prefix,
        "noise_condition": scenario.noise_condition,
        "source": "synthetic",
        "notes": f"scenario={scenario.key} ({scenario.description}); snr_db={snr_db:.1f}; seed={seed}{echo1_note}",
    }
    return audio, meta, {"events": events}


def build_field_rich_recordings(
    out_dir: str | Path = "data/field_rich",
    total: int = 20,
    seed: int = 6060,
    *,
    evaluate: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate `total` active, non-uniform, high-confidence blind clips across 5 scenarios."""
    if total <= 0:
        raise ValueError("total must be positive")
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for idx in range(total):
        scenario = IRREGULAR_SCENARIOS[idx % len(IRREGULAR_SCENARIOS)]
        slot = idx // len(IRREGULAR_SCENARIOS)
        depth_m = float(rng.uniform(22.0, 92.0))
        temp_c = float(rng.uniform(19.0, 35.0))
        # High echo clarity inside 100-7000 Hz while slow drift keeps waveform visibly active
        snr_db = float(rng.uniform(17.0, 23.0))
        echo_atten = float(rng.uniform(0.60, 0.70))
        target_peak = float(rng.uniform(0.68, 0.90))

        # Retry deterministic seed offset if a scenario burst happens to spoil high-confidence multi-echo detection
        best_pack = None
        for attempt in range(12):
            clip_seed = seed * 100 + idx * 20 + attempt + 1
            audio, meta, labels = synthesize_field_rich_clip(
                depth_m=depth_m,
                temp_c=temp_c,
                snr_db=min(25.0, snr_db + max(0, attempt - 5) * 1.0),
                scenario=scenario,
                seed=clip_seed,
                echo_atten=echo_atten,
                target_peak=target_peak,
                sr=SAMPLE_RATE_HZ,
            )
            meta["id"] = f"rec_{idx + 1:04d}"
            meta["wav"] = f"rec_{idx + 1:04d}.wav"
            meta["location"] = f"{scenario.location_prefix}_{slot + 1}"
            save_recording(target_dir, meta["id"], audio, meta, labels)

            wav_path = target_dir / meta["wav"]
            meta_path = target_dir / f"{meta['id']}.json"
            res_t = analyze(wav_path, meta_path, detector="threshold")
            res_m = analyze(wav_path, meta_path, detector="ml")
            sec_rms = np.sqrt(np.mean(audio.reshape(10, -1) ** 2, axis=1))
            min_1s = float(np.min(sec_rms))
            max_min = float(np.max(sec_rms) / max(min_1s, 1e-6))
            ok_thresh = (
                res_t["depth_m"] is not None
                and abs(res_t["depth_m"] - depth_m) / depth_m <= 0.02
                and res_t["confidence"] >= 0.70
                and res_t["echo_count"] >= 2
                and min_1s >= 0.020
                and max_min >= 2.0
            )
            best_pack = (audio, meta, labels, res_t, res_m, sec_rms, min_1s, max_min)
            if ok_thresh:
                break

        assert best_pack is not None
        audio, meta, labels, res_t, res_m, sec_rms, min_1s, max_min = best_pack
        echoes = [ev for ev in labels["events"] if ev["type"] == "echo"]
        rows.append(
            {
                "id": meta["id"],
                "scenario": scenario.key,
                "noise_condition": scenario.noise_condition,
                "location": meta["location"],
                "depth_band": depth_band(depth_m),
                "temp_c": meta["temp_c"],
                "snr_db": round(snr_db, 1),
                "splash_t_s": labels["events"][0]["t_s"],
                "peak_level": round(float(np.max(np.abs(audio))), 3),
                "min_1s_rms": round(min_1s, 4),
                "rms_max_min": round(max_min, 1),
                "echo_count_labels": len(echoes),
                **(
                    {
                        "threshold_depth_m": round(float(res_t["depth_m"]), 2) if res_t["depth_m"] is not None else None,
                        "threshold_echoes": res_t["echo_count"],
                        "threshold_conf": round(float(res_t["confidence"]), 2),
                        "threshold_within_2pct": bool(
                            res_t["depth_m"] is not None and abs(res_t["depth_m"] - depth_m) / depth_m <= 0.02
                        ),
                        "ml_depth_m": round(float(res_m["depth_m"]), 2) if res_m["depth_m"] is not None else None,
                        "ml_conf": round(float(res_m["confidence"]), 2),
                    }
                    if evaluate
                    else {}
                ),
            }
        )

    df = pd.DataFrame(rows)
    manifest_cols = [
        "id",
        "scenario",
        "noise_condition",
        "location",
        "depth_band",
        "temp_c",
        "snr_db",
        "splash_t_s",
        "peak_level",
        "min_1s_rms",
        "rms_max_min",
        "echo_count_labels",
    ]
    df[manifest_cols].to_csv(target_dir / "manifest.csv", index=False)

    summary: dict[str, Any] = {
        "total": len(rows),
        "by_scenario": df["scenario"].value_counts().to_dict(),
        "min_1s_rms_floor": round(float(df["min_1s_rms"].min()), 4),
        "median_rms_max_min": round(float(df["rms_max_min"].median()), 1),
    }
    if evaluate:
        summary["threshold_within_2pct"] = int(df["threshold_within_2pct"].sum())
        summary["threshold_high_conf"] = int((df["threshold_conf"] >= 0.70).sum())
        summary["ml_detected"] = int(df["ml_depth_m"].notna().sum())
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 20 non-silent, varied, high-confidence scenario clips")
    parser.add_argument("--out", default="data/field_rich", help="Output folder")
    parser.add_argument("--n", type=int, default=20, help="Number of recordings")
    parser.add_argument("--seed", type=int, default=6060, help="Random seed")
    args = parser.parse_args()

    rows, summary = build_field_rich_recordings(args.out, total=args.n, seed=args.seed, evaluate=True)
    df = pd.DataFrame(rows)
    print(f"Generated {len(rows)} field_rich blind recordings in {args.out}:")
    print(
        f"Threshold within 2%={summary['threshold_within_2pct']}/{summary['total']}, "
        f"high_conf (>=0.70)={summary['threshold_high_conf']}/{summary['total']} | "
        f"ML detected={summary['ml_detected']}/{summary['total']} | "
        f"min_1s_rms={summary['min_1s_rms_floor']}, median max/min={summary['median_rms_max_min']}x"
    )
    print(
        df[
            [
                "id",
                "scenario",
                "splash_t_s",
                "peak_level",
                "min_1s_rms",
                "rms_max_min",
                "threshold_depth_m",
                "threshold_echoes",
                "threshold_conf",
                "threshold_within_2pct",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
