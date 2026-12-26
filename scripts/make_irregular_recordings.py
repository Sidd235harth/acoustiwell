"""Generate 20 irregular, non-stationary splash + echo recordings across 5 scenarios."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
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

SAMPLE_RATE_HZ = 16000


@dataclass(frozen=True)
class IrregularScenario:
    """Profile for one non-stationary real-world acoustic scenario."""

    key: str
    noise_condition: str
    location_prefix: str
    description: str


IRREGULAR_SCENARIOS: tuple[IrregularScenario, ...] = (
    IrregularScenario("traffic", "traffic", "highway_well", "Erratic passing traffic swells, braking & honks"),
    IrregularScenario("pump_sound", "pump", "pump_house_well", "Surging 50 Hz electric pump hum, starts & valve pops"),
    IrregularScenario("air", "other", "gusty_wind_well", "Wandering wind-pressure drift & erratic air gusts"),
    IrregularScenario("engine_pumping", "pump", "engine_pump_well", "Variable-RPM diesel engine pump chugs & knocks"),
    IrregularScenario("people_talking", "crowd", "courtyard_well", "Intermittent people talking, pauses & bumps"),
)


def _wandering_drift(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Create slow organic sub-12 Hz air/handling drift matching field waveforms."""
    raw = rng.standard_normal(n)
    cutoff = float(rng.uniform(2.0, 9.0))
    slow = _filt(raw, sr, "low", cutoff, order=2)
    # Add occasional deeper barometric / handling swoops
    t = np.arange(n, dtype=np.float64) / sr
    out = _unit(slow)
    for _ in range(int(rng.integers(2, 5))):
        center = float(rng.uniform(0.4, 9.6))
        width = float(rng.uniform(0.15, 0.70))
        sign = 1.0 if rng.random() < 0.5 else -1.0
        out += sign * float(rng.uniform(0.8, 2.2)) * np.exp(-0.5 * ((t - center) / width) ** 2)
    return _unit(out)


def _random_nonstationary_envelope(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Generate an uneven time-varying envelope with quiet pockets and loud surges."""
    t = np.arange(n, dtype=np.float64) / sr
    # Low floor in some intervals, then irregular smooth Gaussian patches
    env = np.full(n, float(rng.uniform(0.12, 0.35)), dtype=np.float64)
    # Smooth random meander
    meander = _filt(rng.standard_normal(n), sr, "low", float(rng.uniform(0.5, 1.8)), order=2)
    meander = (meander - np.min(meander)) / (np.max(meander) - np.min(meander) + 1e-12)
    env += float(rng.uniform(0.3, 0.9)) * (meander ** 2)

    for _ in range(int(rng.integers(3, 7))):
        center = float(rng.uniform(0.3, 9.6))
        width = float(rng.uniform(0.20, 1.10))
        boost = float(rng.uniform(0.6, 2.5))
        env += boost * np.exp(-0.5 * ((t - center) / width) ** 2)
    return env


def _irregular_background(kind: str, n: int, sr: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (audible_band_noise, slow_drift_component) with strongly non-uniform amplitude."""
    t = np.arange(n, dtype=np.float64) / sr
    env = _random_nonstationary_envelope(n, sr, rng)

    if kind == "traffic":
        base = _noise("traffic", n, sr, rng) * env
        # Isolated vehicle pass-by roars & distant horns
        for _ in range(int(rng.integers(2, 4))):
            tc = float(rng.uniform(0.5, 9.3))
            w = float(rng.uniform(0.25, 0.85))
            passby = np.exp(-0.5 * ((t - tc) / w) ** 2)
            base += _unit(_filt(rng.standard_normal(n), sr, "band", [100, 1500], 2)) * passby * float(rng.uniform(1.2, 2.6))
        if rng.random() < 0.75:
            th = float(rng.uniform(0.5, 9.2))
            nh = int(rng.uniform(0.09, 0.22) * sr)
            tt = np.arange(nh) / sr
            f_h = rng.uniform(320.0, 510.0)
            horn = (np.sin(2.0 * np.pi * f_h * tt) + 0.5 * np.sin(2.0 * np.pi * 1.25 * f_h * tt)) * np.hanning(nh)
            _place(base, horn, th, sr, float(rng.uniform(0.9, 1.8)))

    elif kind == "pump_sound":
        # Non-steady pump: voltage sag / duty surge modulation + pipe vibration bursts
        hum = _noise("pump", n, sr, rng) * (0.35 + 0.9 * (env / (np.max(env) + 1e-12)))
        motor = _unit(_filt(rng.standard_normal(n), sr, "band", [150, 2200], 2)) * env * 0.7
        base = hum + motor
        for _ in range(int(rng.integers(2, 6))):
            tc = float(rng.uniform(0.3, 9.6))
            nc = int(rng.uniform(0.015, 0.05) * sr)
            tt = np.arange(nc) / sr
            pop = _filt(rng.standard_normal(nc) * np.exp(-tt / 0.01), sr, "band", [260, 2600], 2)
            pop /= np.max(np.abs(pop)) + 1e-12
            _place(base, pop, tc, sr, float(rng.uniform(0.9, 2.0)))

    elif kind == "air":
        # Calm intervals broken by uneven wind gusts + turbulent hiss surges
        pink = _noise("pink", n, sr, rng)
        turbulence = _unit(_filt(pink, sr, "band", [120, 2000], 2)) * env
        low_gust = _unit(_filt(rng.standard_normal(n), sr, "low", 400, 2)) * (env ** 1.3)
        base = turbulence + 0.75 * low_gust

    elif kind == "engine_pumping":
        # Varying RPM/load diesel engine bursts + intermittent exhaust/knock transients
        f_inst = rng.uniform(16.0, 28.0) + 4.0 * _filt(rng.standard_normal(n), sr, "low", 0.8, 2)
        phase = 2.0 * np.pi * np.cumsum(np.maximum(10.0, f_inst)) / sr
        chug = sum((1.0 / h) * np.sin(h * phase) for h in range(1, 10))
        clatter = _unit(_filt(rng.standard_normal(n), sr, "band", [180, 1900], 2))
        base = _unit(chug) * (0.3 + 0.9 * (env / (np.max(env) + 1e-12))) + 0.65 * clatter * env
        for _ in range(int(rng.integers(3, 7))):
            te = float(rng.uniform(0.25, 9.6))
            ne = int(rng.uniform(0.02, 0.06) * sr)
            tt = np.arange(ne) / sr
            knock = _filt(rng.standard_normal(ne) * np.exp(-tt / 0.012), sr, "band", [220, 2200], 2)
            knock /= np.max(np.abs(knock)) + 1e-12
            _place(base, knock, te, sr, float(rng.uniform(1.0, 2.2)))

    elif kind == "people_talking":
        # Quiet ambient room pockets interrupted by distinct uneven voice bursts & claps/bumps
        base = _noise("crowd", n, sr, rng) * (0.15 + 0.55 * (env / (np.max(env) + 1e-12)))
        for _ in range(int(rng.integers(3, 6))):
            ts = float(rng.uniform(0.25, 9.0))
            dur = float(rng.uniform(0.25, 0.95))
            ns = int(dur * sr)
            tt = np.arange(ns) / sr
            f0 = rng.uniform(105.0, 245.0)
            glottal = sum((1.0 / h) * np.sin(2.0 * np.pi * f0 * h * tt) for h in range(1, 7))
            syll = np.maximum(0.0, np.sin(2.0 * np.pi * rng.uniform(3.5, 6.8) * tt)) * np.hanning(ns)
            voice = _filt(glottal * syll + 0.3 * rng.standard_normal(ns) * syll, sr, "band", [300, 2800], 2)
            voice /= np.max(np.abs(voice)) + 1e-12
            _place(base, voice, ts, sr, float(rng.uniform(1.2, 2.8)))

    else:
        raise ValueError(f"Unsupported scenario key: {kind!r}")

    drift = _wandering_drift(n, sr, rng)
    return _unit(base), drift


def synthesize_irregular_clip(
    depth_m: float,
    temp_c: float,
    snr_db: float,
    scenario: IrregularScenario,
    seed: int,
    *,
    echo_atten: float = 0.55,
    target_peak: float = 0.65,
    sr: int = SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Synthesize a non-uniform, field-like splash + echo recording."""
    rng = np.random.default_rng(seed)
    n = int(DURATION_S * sr)
    # Vary splash location widely (early, middle, or late like real drops)
    t_splash = float(rng.uniform(1.0, 7.6))
    dt = 2.0 * depth_m / _c(temp_c)
    splash = _splash(sr, rng)

    clean = np.zeros(n, dtype=np.float64)
    _place(clean, splash, t_splash, sr, 1.0)
    events: list[dict[str, Any]] = [{"type": "splash", "t_s": round(t_splash, 6)}]

    amp = 1.0
    k = 1
    win = int(SNR_WINDOW_S * sr)
    echo_power: list[float] = []
    while True:
        t_k = t_splash + k * dt
        amp *= echo_atten * float(rng.uniform(0.85, 1.15))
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

    audible_bg, drift = _irregular_background(scenario.key, n, sr, rng)
    drift_gain = float(rng.uniform(0.6, 1.5)) * scale
    mix = clean + scale * audible_bg + drift_gain * drift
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


def build_irregular_recordings(
    out_dir: str | Path = "data/disturbed",
    total: int = 20,
    seed: int = 4040,
    *,
    evaluate: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate `total` non-uniform blind recordings across the 5 scenarios."""
    if total <= 0:
        raise ValueError("total must be positive")
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for idx in range(total):
        scenario = IRREGULAR_SCENARIOS[idx % len(IRREGULAR_SCENARIOS)]
        slot = idx // len(IRREGULAR_SCENARIOS)
        depth_m = float(rng.uniform(16.0, 108.0))
        temp_c = float(rng.uniform(18.0, 35.0))
        snr_db = float(rng.uniform(6.0, 11.0)) if (idx % 3 == 0) else float(rng.uniform(11.0, 17.5))
        echo_atten = float(rng.uniform(0.45, 0.64))
        target_peak = float(rng.uniform(0.24, 0.85))
        clip_seed = seed * 100 + idx + 1

        rec_id = f"rec_{idx + 1:04d}"
        audio, meta, labels = synthesize_irregular_clip(
            depth_m=depth_m,
            temp_c=temp_c,
            snr_db=snr_db,
            scenario=scenario,
            seed=clip_seed,
            echo_atten=echo_atten,
            target_peak=target_peak,
            sr=SAMPLE_RATE_HZ,
        )
        meta["id"] = rec_id
        meta["wav"] = f"{rec_id}.wav"
        meta["location"] = f"{scenario.location_prefix}_{slot + 1}"
        save_recording(target_dir, rec_id, audio, meta, labels)

        # Measure per-second RMS variation to verify waveform inconsistency
        sec_rms = np.sqrt(np.mean(audio.reshape(10, -1) ** 2, axis=1))
        rms_ratio = float(np.max(sec_rms) / max(float(np.min(sec_rms)), 1e-6))

        echoes = [ev for ev in labels["events"] if ev["type"] == "echo"]
        row: dict[str, Any] = {
            "id": rec_id,
            "scenario": scenario.key,
            "noise_condition": scenario.noise_condition,
            "location": meta["location"],
            "depth_band": depth_band(depth_m),
            "temp_c": meta["temp_c"],
            "snr_db": round(snr_db, 1),
            "splash_t_s": labels["events"][0]["t_s"],
            "peak_level": round(float(np.max(np.abs(audio))), 3),
            "rms_cv": round(float(np.std(sec_rms) / max(float(np.mean(sec_rms)), 1e-6)), 2),
            "rms_max_min": round(rms_ratio, 1),
            "echo_count_labels": len(echoes),
        }
        if evaluate:
            wav_path = target_dir / f"{rec_id}.wav"
            meta_path = target_dir / f"{rec_id}.json"
            res_t = analyze(wav_path, meta_path, detector="threshold")
            res_m = analyze(wav_path, meta_path, detector="ml")
            row["threshold_depth_m"] = (
                round(float(res_t["depth_m"]), 2) if res_t["depth_m"] is not None else None
            )
            row["threshold_conf"] = round(float(res_t["confidence"]), 2)
            row["threshold_within_2pct"] = bool(
                res_t["depth_m"] is not None and abs(res_t["depth_m"] - depth_m) / depth_m <= 0.02
            )
            row["ml_within_2pct"] = bool(
                res_m["depth_m"] is not None and abs(res_m["depth_m"] - depth_m) / depth_m <= 0.02
            )
        rows.append(row)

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
        "rms_cv",
        "rms_max_min",
        "echo_count_labels",
    ]
    df[manifest_cols].to_csv(target_dir / "manifest.csv", index=False)

    summary: dict[str, Any] = {"total": len(rows), "by_scenario": df["scenario"].value_counts().to_dict()}
    if evaluate:
        summary["threshold_within_2pct"] = int(df["threshold_within_2pct"].sum())
        summary["ml_within_2pct"] = int(df["ml_within_2pct"].sum())
        summary["threshold_detected"] = int(df["threshold_depth_m"].notna().sum())
        summary["median_rms_max_min"] = round(float(df["rms_max_min"].median()), 1)
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 20 non-uniform multi-scenario blind recordings")
    parser.add_argument("--out", default="data/disturbed", help="Output folder")
    parser.add_argument("--n", type=int, default=20, help="Number of recordings")
    parser.add_argument("--seed", type=int, default=4040, help="Random seed")
    args = parser.parse_args()

    rows, summary = build_irregular_recordings(args.out, total=args.n, seed=args.seed, evaluate=True)
    df = pd.DataFrame(rows)
    print(f"Generated {len(rows)} non-uniform blind recordings in {args.out}:")
    print(
        f"Threshold detected={summary['threshold_detected']}/{summary['total']}, "
        f"within 2%={summary['threshold_within_2pct']}/{summary['total']} | "
        f"ML within 2%={summary['ml_within_2pct']}/{summary['total']} | "
        f"median 1s RMS max/min ratio={summary['median_rms_max_min']}x"
    )
    print(
        df[
            [
                "id",
                "scenario",
                "temp_c",
                "snr_db",
                "splash_t_s",
                "peak_level",
                "rms_max_min",
                "threshold_depth_m",
                "threshold_conf",
                "threshold_within_2pct",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
