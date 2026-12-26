"""Generate 100 blind splash + echo recordings with realistic disturbances across 5 scenarios."""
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
class ScenarioConfig:
    """Acoustic profile for one real-world ambient disturbance scenario."""

    key: str
    noise_condition: str
    location_prefix: str
    description: str


SCENARIOS: tuple[ScenarioConfig, ...] = (
    ScenarioConfig("traffic", "traffic", "roadside_well", "Heavy road traffic, vehicle pass-bys & distant honks"),
    ScenarioConfig("pump_sound", "pump", "electric_pump_well", "Strong 50 Hz electric pump hum & pipe chatter"),
    ScenarioConfig("air", "other", "windy_air_well", "Strong wind gusts & turbulent air across borewell"),
    ScenarioConfig("engine_pumping", "pump", "diesel_pump_well", "Loud diesel engine pump chug & mechanical knocks"),
    ScenarioConfig("people_talking", "crowd", "village_crowd_well", "People talking nearby with voice bursts & chatter"),
)


def _add_scenario_transients(
    bg: np.ndarray,
    kind: str,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Layer realistic transient disturbances appropriate to each scenario."""
    out = bg.copy()
    if kind == "traffic":
        # Passing truck surges + distant horn/bump transients
        t = np.arange(out.size, dtype=np.float64) / sr
        for _ in range(int(rng.integers(2, 5))):
            tc = float(rng.uniform(0.6, 9.2))
            width = float(rng.uniform(0.35, 0.90))
            swell = np.exp(-0.5 * ((t - tc) / width) ** 2)
            out += _unit(_filt(rng.standard_normal(out.size), sr, "band", [120, 1400], 2)) * swell * float(rng.uniform(1.2, 2.2))
        for _ in range(int(rng.integers(1, 3))):
            th = float(rng.uniform(0.4, 9.4))
            nh = int(rng.uniform(0.10, 0.22) * sr)
            tt = np.arange(nh) / sr
            f_h = rng.uniform(340.0, 520.0)
            horn = (np.sin(2.0 * np.pi * f_h * tt) + 0.5 * np.sin(2.0 * np.pi * 1.25 * f_h * tt)) * np.hanning(nh)
            _place(out, horn, th, sr, float(rng.uniform(1.0, 2.0)))

    elif kind == "pump_sound":
        # Cavitation pops / relay clicks on top of pump hum
        for _ in range(int(rng.integers(3, 6))):
            tc = float(rng.uniform(0.3, 9.5))
            nc = int(rng.uniform(0.015, 0.04) * sr)
            tt = np.arange(nc) / sr
            pop = _filt(rng.standard_normal(nc) * np.exp(-tt / 0.008), sr, "band", [300, 3000], 2)
            pop = pop / (np.max(np.abs(pop)) + 1e-12)
            _place(out, pop, tc, sr, float(rng.uniform(1.2, 2.4)))

    elif kind == "air":
        # Heavy turbulent wind buffets (smooth continuous swells, not sharp clicks)
        t = np.arange(out.size, dtype=np.float64) / sr
        for _ in range(int(rng.integers(3, 6))):
            tc = float(rng.uniform(0.4, 9.5))
            width = float(rng.uniform(0.30, 0.85))
            gust = np.exp(-0.5 * ((t - tc) / width) ** 2)
            turbulence = _unit(_filt(rng.standard_normal(out.size), sr, "band", [120, 1200], 2))
            out += turbulence * gust * float(rng.uniform(1.4, 2.6))

    elif kind == "engine_pumping":
        # Metallic engine ticks / exhaust chugs across recording
        for _ in range(int(rng.integers(4, 8))):
            te = float(rng.uniform(0.25, 9.6))
            ne = int(rng.uniform(0.02, 0.05) * sr)
            tt = np.arange(ne) / sr
            knock = _filt(rng.standard_normal(ne) * np.exp(-tt / 0.01), sr, "band", [250, 2200], 2)
            knock = knock / (np.max(np.abs(knock)) + 1e-12)
            _place(out, knock, te, sr, float(rng.uniform(1.4, 2.6)))

    elif kind == "people_talking":
        # Distinct spoken phrases / interjections at random intervals
        for _ in range(int(rng.integers(3, 6))):
            ts = float(rng.uniform(0.3, 9.0))
            dur = float(rng.uniform(0.25, 0.65))
            ns = int(dur * sr)
            tt = np.arange(ns) / sr
            f0 = rng.uniform(110.0, 240.0)
            glottal = sum((1.0 / h) * np.sin(2.0 * np.pi * f0 * h * tt) for h in range(1, 7))
            syll = np.maximum(0.0, np.sin(2.0 * np.pi * rng.uniform(4.0, 7.0) * tt)) * np.hanning(ns)
            voice = _filt(glottal * syll + 0.3 * rng.standard_normal(ns) * syll, sr, "band", [320, 2800], 2)
            voice = voice / (np.max(np.abs(voice)) + 1e-12)
            _place(out, voice, ts, sr, float(rng.uniform(1.5, 3.0)))

    return _unit(out)


def _scenario_noise(kind: str, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize unit-variance background noise matching the requested field scenario."""
    t = np.arange(n, dtype=np.float64) / sr
    if kind == "traffic":
        base = _noise("traffic", n, sr, rng)
    elif kind == "pump_sound":
        # Strengthen upper harmonics + motor broadband roar so waveform is visibly rough
        base = 0.70 * _noise("pump", n, sr, rng) + 0.45 * _unit(_filt(rng.standard_normal(n), sr, "band", [180, 2400], 2))
    elif kind == "air":
        base_pink = _noise("pink", n, sr, rng)
        gust_env = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.4, 1.3) * t + rng.uniform(0, 2 * np.pi))
        low_wind = _unit(_filt(rng.standard_normal(n), sr, "low", 450, 3))
        air_rush = _unit(_filt(base_pink, sr, "band", [250, 2600], 2)) * gust_env
        base = _unit(0.60 * low_wind + 0.60 * air_rush)
    elif kind == "engine_pumping":
        f_fire = rng.uniform(18.0, 30.0)
        thump = sum(
            (1.0 / h) * np.sin(2.0 * np.pi * f_fire * h * t + rng.uniform(0, 2 * np.pi))
            for h in range(1, 13)
        )
        chug_mod = 0.55 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * f_fire * t))
        clatter = _unit(_filt(rng.standard_normal(n), sr, "band", [220, 2200], 2)) * chug_mod
        rumble = _unit(_filt(rng.standard_normal(n), sr, "low", 220, 3))
        base = _unit(0.55 * _unit(thump) + 0.45 * clatter + 0.25 * rumble)
    elif kind == "people_talking":
        crowd_base = _noise("crowd", n, sr, rng)
        voices = np.zeros(n, dtype=np.float64)
        for _ in range(3):
            f0 = rng.uniform(110.0, 230.0)
            glottal = sum(
                (1.0 / h) * np.sin(2.0 * np.pi * (f0 * h) * t + rng.uniform(0, 2 * np.pi))
                for h in range(1, 7)
            )
            env = np.maximum(
                0.0,
                np.sin(2.0 * np.pi * rng.uniform(3.0, 5.5) * t + rng.uniform(0, 2 * np.pi)),
            ) ** 2
            phrase = _filt(glottal * env + 0.3 * rng.standard_normal(n) * env, sr, "band", [320, 2800], 2)
            voices += _unit(phrase)
        base = _unit(0.50 * crowd_base + 0.60 * _unit(voices))
    else:
        raise ValueError(f"Unsupported scenario key: {kind!r}")

    return _add_scenario_transients(_unit(base), kind, sr, rng)


def synthesize_scenario_clip(
    depth_m: float,
    temp_c: float,
    snr_db: float,
    scenario: ScenarioConfig,
    seed: int,
    *,
    echo_atten: float = 0.58,
    sr: int = SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Generate one contract-v1 splash + echo clip with noticeable disturbance."""
    rng = np.random.default_rng(seed)
    n = int(DURATION_S * sr)
    t_splash = float(rng.uniform(1.2, 4.8))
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
    p_sig = float(np.mean(clean[i_s : i_s + win] ** 2))
    scale = float(np.sqrt(p_sig / (10.0 ** (snr_db / 10.0))))
    for ev, pe in zip(events[1:], echo_power):
        ev["echo_snr_db"] = round(float(10.0 * np.log10(pe / (scale ** 2 + 1e-18))), 1)

    bg = _scenario_noise(scenario.key, n, sr, rng)
    mix = clean + scale * bg
    audio = (mix * (0.9 / max(float(np.max(np.abs(mix))), 1e-12))).astype(np.float32)
    audio = np.clip(audio, -1.0, 1.0)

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


def build_scenario_recordings(
    out_dir: str | Path = "data/scenarios",
    total: int = 100,
    seed: int = 2026,
    *,
    evaluate: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate `total` disturbed scenario recordings with blind metadata (`true_depth_m=None`)."""
    if total <= 0:
        raise ValueError("total must be positive")
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for idx in range(total):
        scenario = SCENARIOS[idx % len(SCENARIOS)]
        slot = idx // len(SCENARIOS)
        depth_m = float(16.0 + (slot / max(1, (total // len(SCENARIOS)) - 1)) * 96.0 + rng.uniform(-1.5, 1.5))
        depth_m = float(np.clip(depth_m, 15.0, 115.0))
        temp_c = float(rng.uniform(18.0, 36.0))
        # Mix moderate disturbance (11-17 dB) and heavy disturbance (6-11 dB)
        snr_db = float(rng.uniform(6.0, 11.0)) if (idx % 3 == 0) else float(rng.uniform(11.0, 17.5))
        echo_atten = float(rng.uniform(0.50, 0.65))
        clip_seed = seed * 1000 + idx + 1

        rec_id = f"rec_{idx + 1:04d}"
        audio, meta, labels = synthesize_scenario_clip(
            depth_m=depth_m,
            temp_c=temp_c,
            snr_db=snr_db,
            scenario=scenario,
            seed=clip_seed,
            echo_atten=echo_atten,
            sr=SAMPLE_RATE_HZ,
        )
        meta["id"] = rec_id
        meta["wav"] = f"{rec_id}.wav"
        meta["location"] = f"{scenario.location_prefix}_{(slot % 4) + 1}"
        save_recording(target_dir, rec_id, audio, meta, labels)

        echoes = [ev for ev in labels["events"] if ev["type"] == "echo"]
        row: dict[str, Any] = {
            "id": rec_id,
            "scenario": scenario.key,
            "noise_condition": scenario.noise_condition,
            "location": meta["location"],
            "depth_band": depth_band(depth_m),
            "temp_c": meta["temp_c"],
            "snr_db": round(snr_db, 1),
            "echo_count_labels": len(echoes),
        }
        if evaluate:
            wav_path = target_dir / f"{rec_id}.wav"
            meta_path = target_dir / f"{rec_id}.json"
            res_t = analyze(wav_path, meta_path, detector="threshold")
            res_m = analyze(wav_path, meta_path, detector="ml")
            row["threshold_detected"] = res_t["depth_m"] is not None
            row["ml_detected"] = res_m["depth_m"] is not None
            row["threshold_within_2pct"] = bool(
                res_t["depth_m"] is not None and abs(res_t["depth_m"] - depth_m) / depth_m <= 0.02
            )
            row["ml_within_2pct"] = bool(
                res_m["depth_m"] is not None and abs(res_m["depth_m"] - depth_m) / depth_m <= 0.02
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    manifest_cols = ["id", "scenario", "noise_condition", "location", "depth_band", "temp_c", "snr_db", "echo_count_labels"]
    df[manifest_cols].to_csv(target_dir / "manifest.csv", index=False)

    summary: dict[str, Any] = {"total": len(rows), "by_scenario": df["scenario"].value_counts().to_dict()}
    if evaluate:
        summary["threshold_detected"] = int(df["threshold_detected"].sum())
        summary["ml_detected"] = int(df["ml_detected"].sum())
        summary["threshold_within_2pct"] = int(df["threshold_within_2pct"].sum())
        summary["ml_within_2pct"] = int(df["ml_within_2pct"].sum())
        summary["by_scenario_eval"] = (
            df.groupby("scenario")[["threshold_detected", "threshold_within_2pct", "ml_detected", "ml_within_2pct"]]
            .sum()
            .to_dict(orient="index")
        )
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 100 multi-scenario blind splash + echo clips")
    parser.add_argument("--out", default="data/scenarios", help="Target directory")
    parser.add_argument("--n", type=int, default=100, help="Number of recordings to generate")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    rows, summary = build_scenario_recordings(args.out, total=args.n, seed=args.seed, evaluate=True)
    print(f"Generated {len(rows)} noisy blind splash+echo clips in {args.out}")
    print("Counts by scenario:", summary["by_scenario"])
    print(
        f"Threshold: detected={summary['threshold_detected']}/{summary['total']}, "
        f"within 2%={summary['threshold_within_2pct']}/{summary['total']} | "
        f"ML: detected={summary['ml_detected']}/{summary['total']}, "
        f"within 2%={summary['ml_within_2pct']}/{summary['total']}"
    )
    print(pd.DataFrame(summary["by_scenario_eval"]).T.to_string())


if __name__ == "__main__":
    main()
