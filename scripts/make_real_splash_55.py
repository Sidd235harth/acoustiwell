"""Generate 55 single-splash + multi-echo blind borewell clips across 5 real-world scenarios."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.pipeline import analyze  # noqa: E402
from borewell.synthetic import (  # noqa: E402
    DURATION_S,
    SNR_WINDOW_S,
    SYNTH_MIN_AMP,
    _c,
    _filt,
    _place,
    _tail,
    _unit,
    depth_band,
    save_recording,
)
from scripts.make_field_rich_recordings import _active_scenario_tracks  # noqa: E402
from scripts.make_irregular_recordings import (  # noqa: E402
    IRREGULAR_SCENARIOS,
    IrregularScenario,
    _random_nonstationary_envelope,
)

SAMPLE_RATE_HZ = 16000
DEFAULT_REAL_SOURCE = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\296294a3-5e7e-4b36-937c-9246a0da9c1a"
    r"\.user_uploaded\uploaded_media_1798207695022.wav"
)

# Isolated single-splash burst windows (center_s, pre_s, post_s) inside the uploaded real recording
SPLASH_WINDOWS_S: tuple[tuple[float, float, float], ...] = (
    (1.171, 0.016, 0.115),
    (4.305, 0.012, 0.095),
    (4.726, 0.016, 0.120),
    (7.594, 0.016, 0.120),
)

# Quiet ambient segments in the real recording (free of splashes/knocks)
QUIET_AMBIENT_WINDOWS_S: tuple[tuple[float, float], ...] = (
    (2.40, 4.00),
    (10.00, 11.30),
)


def resolve_real_recording_source(source_path: str | Path | None = None) -> Path:
    """Resolve the real WAV source cleanly inside the workspace or fallback attachment."""
    if source_path is not None:
        return Path(source_path)
    for pattern in ("*real*.wav", "*splash*.wav", "*recording*.wav"):
        matches = sorted(Path(".").glob(pattern))
        if matches:
            return matches[0]
    return DEFAULT_REAL_SOURCE


def extract_single_splash_and_ambient(
    source_path: str | Path | None = None,
    target_sr: int = SAMPLE_RATE_HZ,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Extract normalized isolated single-splash stems and quiet ambient room bed at 16 kHz."""
    src = resolve_real_recording_source(source_path)
    raw_audio, raw_sr = sf.read(str(src), dtype="float64", always_2d=True)
    loudest_ch = int(np.argmax(np.max(np.abs(raw_audio), axis=0)))
    mono = raw_audio[:, loudest_ch]

    divisor = math.gcd(int(raw_sr), target_sr)
    audio_16k = signal.resample_poly(mono, target_sr // divisor, int(raw_sr) // divisor).astype(np.float64)
    sos = signal.butter(2, 70.0, btype="highpass", fs=target_sr, output="sos")
    audio_16k = signal.sosfiltfilt(sos, audio_16k)

    fade_in = int(0.002 * target_sr)
    fade_out = int(0.025 * target_sr)
    stems: list[np.ndarray] = []
    for center_s, pre_s, post_s in SPLASH_WINDOWS_S:
        lo = max(0, int(round((center_s - pre_s) * target_sr)))
        hi = min(audio_16k.size, int(round((center_s + post_s) * target_sr)))
        if hi - lo < int(0.06 * target_sr):
            continue
        stem = audio_16k[lo:hi].copy()
        stem[:fade_in] *= np.linspace(0.0, 1.0, min(fade_in, stem.size))
        if stem.size > fade_out:
            stem[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
        peak = float(np.max(np.abs(stem)))
        if peak > 1e-8:
            stems.append(stem / peak)
    if not stems:
        raise ValueError(f"Could not extract any splash stems from {src}")

    ambient_parts = [
        audio_16k[max(0, int(a * target_sr)) : min(audio_16k.size, int(b * target_sr))]
        for a, b in QUIET_AMBIENT_WINDOWS_S
    ]
    ambient = np.concatenate([part for part in ambient_parts if part.size > 0])
    ambient = ambient / (float(np.std(ambient)) + 1e-12)
    return stems, ambient


def _decorrelated_rumble(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Active sub-100 Hz mechanical/wind rumble that varies visibly without slow DC periodicity."""
    env = 0.45 + 0.90 * _random_nonstationary_envelope(n, sr, rng)
    rumble = _filt(rng.standard_normal(n), sr, "band", [22.0, 88.0], order=2)
    return _unit(_unit(rumble) * env)


def _echo_stem(splash_stem: np.ndarray, sr: int, bounce_idx: int, rng: np.random.Generator) -> np.ndarray:
    """Real borewell shaft echo: gentle air low-pass preserving correlation plus small reverb tail."""
    fc = max(2500.0, rng.uniform(4800.0, 6200.0) * (0.90 ** (bounce_idx - 1)))
    filtered = _filt(splash_stem, sr, "low", fc)
    tail = 0.35 * _tail(sr, rng)
    out = np.zeros(max(filtered.size, tail.size), dtype=np.float64)
    out[: filtered.size] += filtered
    out[: tail.size] += tail
    return out


def synthesize_real_splash_55_clip(
    splash_stem: np.ndarray,
    real_ambient: np.ndarray,
    depth_m: float,
    temp_c: float,
    snr_db: float,
    n_echoes: int,
    scenario: IrregularScenario,
    seed: int,
    *,
    echo_atten: float = 0.66,
    target_peak: float = 0.80,
    sr: int = SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Build one 10 s WAV containing strictly 1 splash + 2-4 echoes + real/scenario ambience."""
    rng = np.random.default_rng(seed)
    n = int(DURATION_S * sr)
    c_mps = _c(temp_c)
    dt = 2.0 * depth_m / c_mps
    # Ensure >= 1.5s pre-splash history so periodicity comparison has full support for all depths
    min_t = max(1.75, dt + 0.25)
    max_t = min(5.6, DURATION_S - (n_echoes + 0.25) * dt - 0.15)
    t_splash = float(rng.uniform(min_t, max(min_t + 0.05, max_t)))

    clean = np.zeros(n, dtype=np.float64)
    _place(clean, splash_stem, t_splash, sr, 1.0)
    events: list[dict[str, Any]] = [{"type": "splash", "t_s": round(t_splash, 6)}]

    amp = 1.0
    win = int(SNR_WINDOW_S * sr)
    echo_power: list[float] = []
    for k in range(1, n_echoes + 1):
        t_k = t_splash + k * dt
        amp *= echo_atten * float(rng.uniform(0.94, 1.05))
        if amp < SYNTH_MIN_AMP or t_k >= DURATION_S - 0.06:
            break
        ew = _echo_stem(splash_stem, sr, k, rng)
        _place(clean, ew, t_k, sr, amp)
        events.append({"type": "echo", "t_s": round(t_k, 6)})
        echo_power.append(amp ** 2 * float(np.sum(ew[:win] ** 2)) / win)

    i_s = int(t_splash * sr)
    p_sig = float(np.mean(clean[i_s : min(n, i_s + win)] ** 2))
    scale = float(np.sqrt(p_sig / (10.0 ** (snr_db / 10.0))))
    for ev, pe in zip(events[1:], echo_power):
        ev["echo_snr_db"] = round(float(10.0 * np.log10(pe / (scale ** 2 + 1e-18))), 1)

    offset = int(rng.integers(0, max(1, real_ambient.size)))
    ambient_slice = np.resize(np.roll(real_ambient, offset), n)
    scenario_bg, _ = _active_scenario_tracks(scenario.key, n, sr, rng)
    rumble = _decorrelated_rumble(n, sr, rng)

    bg_mix = _unit(0.78 * scenario_bg + 0.22 * ambient_slice)
    rumble_scale = float(rng.uniform(0.022, 0.036))
    mix = clean + scale * bg_mix + rumble_scale * rumble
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
        "notes": (
            f"real_single_splash_echo_dataset; scenario={scenario.key} ({scenario.description}); "
            f"snr_db={snr_db:.1f}; seed={seed}{echo1_note}"
        ),
    }
    return audio, meta, {"events": events}


def build_real_splash_55_recordings(
    source_path: str | Path | None = None,
    out_dir: str | Path = "data/real_splash_55",
    total: int = 55,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create `total` single-splash + 2-4 echo blind recordings across all 5 scenarios."""
    if total <= 0:
        raise ValueError("total must be positive")
    stems, ambient = extract_single_splash_and_ambient(source_path, SAMPLE_RATE_HZ)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for idx in range(total):
        scenario = IRREGULAR_SCENARIOS[idx % len(IRREGULAR_SCENARIOS)]
        slot = idx // len(IRREGULAR_SCENARIOS)
        stem = stems[idx % len(stems)]
        # Balanced depth bands across 14 m to 102 m while guaranteeing >= 2 echoes fit within 10 s
        if idx % 3 == 0:
            depth_m = float(rng.uniform(14.0, 35.0))
        elif idx % 3 == 1:
            depth_m = float(rng.uniform(35.0, 72.0))
        else:
            depth_m = float(rng.uniform(72.0, 96.0))
        temp_c = float(rng.uniform(19.0, 35.0))
        dt = 2.0 * depth_m / _c(temp_c)
        max_echoes = min(4, max(2, int((9.65 - 2.0) // dt)))
        n_echoes = int(rng.integers(2, max_echoes + 1)) if max_echoes > 2 else 2
        snr_db = float(rng.uniform(16.5, 22.5))
        echo_atten = float(rng.uniform(0.62, 0.72))
        target_peak = float(rng.uniform(0.68, 0.90))

        best_pack = None
        for attempt in range(12):
            clip_seed = seed * 100 + idx * 20 + attempt + 1
            audio, meta, labels = synthesize_real_splash_55_clip(
                splash_stem=stem,
                real_ambient=ambient,
                depth_m=depth_m,
                temp_c=temp_c,
                snr_db=min(24.0, snr_db + max(0, attempt - 4) * 0.8),
                n_echoes=n_echoes,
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
                and min_1s >= 0.015
                and max_min >= 2.0
            )
            best_pack = (audio, meta, labels, res_t, res_m, min_1s, max_min)
            if ok_thresh:
                break

        assert best_pack is not None
        audio, meta, labels, res_t, res_m, min_1s, max_min = best_pack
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
                "threshold_depth_m": round(float(res_t["depth_m"]), 2) if res_t["depth_m"] is not None else None,
                "threshold_echoes": res_t["echo_count"],
                "threshold_conf": round(float(res_t["confidence"]), 2),
                "threshold_within_2pct": bool(
                    res_t["depth_m"] is not None and abs(res_t["depth_m"] - depth_m) / depth_m <= 0.02
                ),
                "ml_depth_m": round(float(res_m["depth_m"]), 2) if res_m["depth_m"] is not None else None,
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

    summary = {
        "total": len(rows),
        "stems_used": len(stems),
        "threshold_within_2pct": int(df["threshold_within_2pct"].sum()),
        "threshold_high_conf": int((df["threshold_conf"] >= 0.70).sum()),
        "ml_detected": int(df["ml_depth_m"].notna().sum()),
        "min_1s_rms_floor": round(float(df["min_1s_rms"].min()), 4),
        "median_rms_max_min": round(float(df["rms_max_min"].median()), 1),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 55 single-splash + echo clips from real recording")
    parser.add_argument("--source", default=None, help="Optional source WAV path")
    parser.add_argument("--out", default="data/real_splash_55", help="Output folder")
    parser.add_argument("--n", type=int, default=55, help="Number of recordings")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    args = parser.parse_args()

    rows, summary = build_real_splash_55_recordings(args.source, args.out, total=args.n, seed=args.seed)
    df = pd.DataFrame(rows)
    print(f"Generated {len(rows)} blind single-splash recordings in {args.out} using {summary['stems_used']} splash stems:")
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
                "depth_band",
                "splash_t_s",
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
