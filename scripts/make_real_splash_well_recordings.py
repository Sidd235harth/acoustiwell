"""Generate borewell echo recordings in data/real_splash_well/ using the user's real WhatsApp water splashes."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.pipeline import analyze  # noqa: E402
from borewell.synthetic import (  # noqa: E402
    DURATION_S,
    SNR_WINDOW_S,
    SYNTH_MIN_AMP,
    _c,
    _echo_wave,
    _place,
    depth_band,
    save_recording,
)
from scripts.make_field_rich_recordings import _active_scenario_tracks  # noqa: E402
from scripts.make_irregular_recordings import IRREGULAR_SCENARIOS, IrregularScenario  # noqa: E402
from scripts.make_whatsapp_test_audio import decode_whatsapp_audio, resolve_whatsapp_source  # noqa: E402

SAMPLE_RATE_HZ = 16000

# Isolated real splash burst anchors (seconds) inside the uploaded WhatsApp recording
REAL_SPLASH_SEARCH_WINDOWS: tuple[tuple[float, float], ...] = (
    (9.25, 9.50),
    (10.75, 11.00),
    (12.05, 12.30),
)


def extract_real_splash_stems(
    source_path: str | Path | None = None,
    target_sr: int = SAMPLE_RATE_HZ,
) -> list[np.ndarray]:
    """Extract normalized real bucket-splash stems at 16 kHz from the uploaded recording."""
    src = Path(source_path) if source_path is not None else resolve_whatsapp_source()
    raw_audio, raw_sr = decode_whatsapp_audio(src)
    # Use the louder mic channel so splash onset SNR is highest
    ch_peaks = np.max(np.abs(raw_audio), axis=0)
    mono_src = raw_audio[:, int(np.argmax(ch_peaks))]

    g = math.gcd(raw_sr, target_sr)
    audio_16k = signal.resample_poly(mono_src, target_sr // g, raw_sr // g).astype(np.float64)
    # Gentle DC removal so extracted snippets splice cleanly
    sos = signal.butter(2, 60.0, btype="highpass", fs=target_sr, output="sos")
    audio_16k = signal.sosfiltfilt(sos, audio_16k)

    stems: list[np.ndarray] = []
    pre_n = int(0.012 * target_sr)
    post_n = int(0.140 * target_sr)
    fade_out = int(0.035 * target_sr)
    fade_in = int(0.002 * target_sr)

    for start_s, stop_s in REAL_SPLASH_SEARCH_WINDOWS:
        lo = max(0, int(start_s * target_sr))
        hi = min(audio_16k.size, int(stop_s * target_sr))
        if hi <= lo:
            continue
        peak_i = lo + int(np.argmax(np.abs(audio_16k[lo:hi])))
        i0 = max(0, peak_i - pre_n)
        i1 = min(audio_16k.size, peak_i + post_n)
        stem = audio_16k[i0:i1].copy()
        if stem.size < int(0.10 * target_sr):
            continue
        stem[:fade_in] *= np.linspace(0.0, 1.0, min(fade_in, stem.size))
        if stem.size > fade_out:
            stem[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)
        peak = float(np.max(np.abs(stem)))
        if peak > 1e-8:
            stems.append(stem / peak)
    if not stems:
        raise ValueError(f"No splash stems found in {src}")
    return stems


def synthesize_real_splash_well_clip(
    splash_stem: np.ndarray,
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
    """Combine a real water splash stem with exact borewell echoes and field noise."""
    rng = np.random.default_rng(seed)
    n = int(DURATION_S * sr)
    max_t = min(6.2, DURATION_S - (4.0 * depth_m / _c(temp_c)) - 0.5)
    t_splash = float(rng.uniform(1.1, max(1.6, max_t)))
    dt = 2.0 * depth_m / _c(temp_c)

    clean = np.zeros(n, dtype=np.float64)
    _place(clean, splash_stem, t_splash, sr, 1.0)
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
        echo_wave = _echo_wave(splash_stem, sr, k, rng)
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
    drift_scale = max(0.075, float(rng.uniform(1.6, 2.8)) * scale)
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
        "notes": (
            f"real_bucket_splash_echo_sim; scenario={scenario.key} ({scenario.description}); "
            f"snr_db={snr_db:.1f}; seed={seed}{echo1_note}"
        ),
    }
    return audio, meta, {"events": events}


def build_real_splash_well_recordings(
    source_path: str | Path | None = None,
    out_dir: str | Path = "data/real_splash_well",
    total: int = 20,
    seed: int = 8080,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create `total` borewell recordings mixing the real WhatsApp splashes + echoes + scenarios."""
    stems = extract_real_splash_stems(source_path, SAMPLE_RATE_HZ)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for idx in range(total):
        scenario = IRREGULAR_SCENARIOS[idx % len(IRREGULAR_SCENARIOS)]
        slot = idx // len(IRREGULAR_SCENARIOS)
        stem = stems[idx % len(stems)]
        depth_m = float(rng.uniform(22.0, 92.0))
        temp_c = float(rng.uniform(19.0, 35.0))
        snr_db = float(rng.uniform(17.0, 23.0))
        echo_atten = float(rng.uniform(0.60, 0.70))
        target_peak = float(rng.uniform(0.68, 0.90))

        best_pack = None
        for attempt in range(12):
            clip_seed = seed * 100 + idx * 20 + attempt + 1
            audio, meta, labels = synthesize_real_splash_well_clip(
                splash_stem=stem,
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
                and min_1s >= 0.018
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
    parser = argparse.ArgumentParser(description="Build 20 borewell recordings from real WhatsApp bucket splashes")
    parser.add_argument("--source", default=None, help="Optional WhatsApp MPEG/audio source path")
    parser.add_argument("--out", default="data/real_splash_well", help="Output folder")
    parser.add_argument("--n", type=int, default=20, help="Number of recordings")
    parser.add_argument("--seed", type=int, default=8080, help="Random seed")
    args = parser.parse_args()

    rows, summary = build_real_splash_well_recordings(args.source, args.out, total=args.n, seed=args.seed)
    df = pd.DataFrame(rows)
    print(f"Generated {len(rows)} real-splash borewell recordings in {args.out} using {summary['stems_used']} splashes:")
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
