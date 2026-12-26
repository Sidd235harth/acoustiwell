"""Create 48 kHz 16-bit noisy test recordings in test_audio/ from the WhatsApp voice audio."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import io
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy import signal
import soundfile as sf

DEFAULT_WHATSAPP_SOURCE = Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\296294a3-5e7e-4b36-937c-9246a0da9c1a"
    r"\.user_uploaded\media_1798190145830_3509225a.mpeg"
)
TARGET_SR = 48000
MAX_PCM_PEAK = 0.99
SNR_LEVELS: tuple[tuple[str, float], ...] = (("light", 15.0), ("heavy", 5.0))


@dataclass(frozen=True)
class NoiseScenario:
    """Definition for one additive noise scenario."""

    key: str
    title: str
    description: str


SCENARIOS: tuple[NoiseScenario, ...] = (
    NoiseScenario("traffic", "Traffic", "Low-frequency road rumble, passing vehicle swells & distant horn"),
    NoiseScenario("pump", "Pump", "Electric 50 Hz borewell pump hum harmonics + motor hiss"),
    NoiseScenario("air", "Air", "Outdoor wind gusts & turbulent air movement across mic"),
    NoiseScenario("engine_pumping", "Engine pumping", "Combustion diesel engine chug & mechanical clatter"),
    NoiseScenario("people_talking", "People talking", "Overlapping nearby crowd chatter & spoken phrases"),
    NoiseScenario("all_mixed", "All mixed", "Combined traffic, pump, wind, engine pumping & people talking"),
)


def resolve_whatsapp_source() -> Path:
    """Use a WhatsApp audio file in the workspace if present, else the uploaded attachment."""
    local = sorted(Path(".").glob("*WhatsApp*.mpeg")) + sorted(Path(".").glob("*.mpeg"))
    return local[0] if local else DEFAULT_WHATSAPP_SOURCE


def decode_whatsapp_audio(source_path: str | Path) -> tuple[np.ndarray, int]:
    """Decode uploaded WhatsApp MP3/MPEG cleanly, ignoring any trailing non-MPEG OppoMark metadata."""
    raw = Path(source_path).read_bytes()
    # Strip appended Oppo recorder metadata tag cleanly if present; fallback frame-by-frame.
    marker = raw.find(b"oppoMark")
    if marker > 0:
        for end in range(marker, max(0, marker - 512), -1):
            try:
                audio, sr = sf.read(io.BytesIO(raw[:end]), dtype="float64", always_2d=True)
                return audio, int(sr)
            except sf.LibsndfileError:
                continue

    chunks: list[np.ndarray] = []
    with sf.SoundFile(io.BytesIO(raw)) as handle:
        sr = int(handle.samplerate)
        while True:
            try:
                block = handle.read(1152, dtype="float64", always_2d=True)
            except sf.LibsndfileError:
                break
            if block.size == 0:
                break
            chunks.append(block)
    if not chunks:
        raise ValueError(f"Could not decode audio frames from {source_path}")
    return np.vstack(chunks), sr


def _resample_if_needed(audio: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample only when native sample rate differs from target_sr."""
    if sr == target_sr:
        return audio
    import math

    g = math.gcd(sr, target_sr)
    return signal.resample_poly(audio, target_sr // g, sr // g, axis=0).astype(np.float64)


def _filt_stereo(x: np.ndarray, sr: int, btype: str, fc: float | tuple[float, float], order: int = 2) -> np.ndarray:
    sos = signal.butter(order, fc, btype=btype, fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def _unit_rms(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x)))
    return x / rms if rms > 1e-12 else x


def _active_signal_rms(clean: np.ndarray, sr: int) -> float:
    """Measure RMS over active 50 ms signal blocks so long quiet pauses don't under-estimate SNR."""
    block = max(1, int(0.05 * sr))
    usable = (clean.shape[0] // block) * block
    if usable == 0:
        return float(np.sqrt(np.mean(clean * clean)))
    frames = clean[:usable].reshape(-1, block, clean.shape[1])
    blk_rms = np.sqrt(np.mean(frames * frames, axis=(1, 2)))
    floor = max(0.004, float(np.percentile(blk_rms, 25)) * 2.0)
    active = blk_rms[blk_rms > floor]
    if active.size == 0:
        return float(np.sqrt(np.mean(clean * clean)))
    return float(np.sqrt(np.mean(active * active)))


def _stereo_pair(n: int, rng: np.random.Generator, corr: float = 0.7) -> np.ndarray:
    """Generate correlated stereo base noise so L/R sounds natural rather than disconnected."""
    common = rng.standard_normal((n, 1))
    indep = rng.standard_normal((n, 2))
    a = np.sqrt(corr)
    b = np.sqrt(max(0.0, 1.0 - corr))
    return a * common + b * indep


def synthesize_noise(kind: str, n: int, sr: int, channels: int, seed: int) -> np.ndarray:
    """Synthesize unit-RMS additive noise at 48 kHz matching one requested scenario."""
    rng = np.random.default_rng(seed)
    guard = sr
    n_gen = n + 2 * guard
    t = np.arange(n_gen, dtype=np.float64)[:, None] / sr

    def crop(arr: np.ndarray) -> np.ndarray:
        return _unit_rms(arr[guard : guard + n])

    def make_mono_or_stereo(corr: float = 0.75) -> np.ndarray:
        if channels == 1:
            return rng.standard_normal((n_gen, 1))
        return _stereo_pair(n_gen, rng, corr=corr)[:, :channels]

    if kind == "traffic":
        rumble = _unit_rms(_filt_stereo(make_mono_or_stereo(0.85), sr, "low", 220.0, 3))
        swell = 1.0 + 0.55 * np.sin(2.0 * np.pi * rng.uniform(0.15, 0.45) * t + rng.uniform(0, 2 * np.pi))
        tire = _unit_rms(_filt_stereo(make_mono_or_stereo(0.65), sr, "band", (220.0, 1800.0), 2))
        noise = rumble * swell + 0.35 * tire
        # Distant brief horn swells inside interior window
        for _ in range(2):
            tc = guard + int(rng.uniform(0.8, max(1.0, n / sr - 0.8)) * sr)
            nh = int(rng.uniform(0.12, 0.25) * sr)
            if tc + nh < guard + n:
                tt = np.arange(nh, dtype=np.float64)[:, None] / sr
                fh = float(rng.uniform(340.0, 490.0))
                horn = (
                    np.sin(2.0 * np.pi * fh * tt) + 0.55 * np.sin(2.0 * np.pi * 1.25 * fh * tt)
                ) * np.hanning(nh)[:, None]
                noise[tc : tc + nh] += 0.35 * horn
        return crop(noise)

    if kind == "pump":
        f_base = float(rng.uniform(49.8, 50.2))
        hum = np.zeros((n_gen, channels), dtype=np.float64)
        for h in range(1, 18):
            ph = rng.uniform(0.0, 2.0 * np.pi, size=(1, channels))
            hum += (rng.uniform(0.6, 1.3) / h) * np.sin(2.0 * np.pi * f_base * h * t + ph)
        motor_hiss = _unit_rms(_filt_stereo(make_mono_or_stereo(0.8), sr, "band", (180.0, 3200.0), 2))
        return crop(_unit_rms(hum) + 0.25 * motor_hiss)

    if kind == "air":
        # 1/f wind spectrum + gust envelope swells
        spec = np.fft.rfft(make_mono_or_stereo(0.75), axis=0)
        freqs = np.fft.rfftfreq(n_gen, 1.0 / sr)[:, None]
        freqs[0] = freqs[1] if freqs.size > 1 else 1.0
        pink = np.fft.irfft(spec / np.sqrt(freqs), n=n_gen, axis=0)
        gust = 0.55 + 0.45 * np.sin(2.0 * np.pi * rng.uniform(0.35, 0.95) * t + rng.uniform(0, 2 * np.pi))
        low_air = _unit_rms(_filt_stereo(pink, sr, "low", 480.0, 2))
        mid_rush = _unit_rms(_filt_stereo(pink, sr, "band", (350.0, 2600.0), 2))
        return crop((0.75 * low_air + 0.55 * mid_rush) * gust)

    if kind == "engine_pumping":
        # Diesel engine pump chugging (18-28 Hz combustion pulses + mechanical clatter)
        f_inst = float(rng.uniform(18.0, 27.0)) + 1.5 * np.sin(2.0 * np.pi * 0.4 * t)
        phase = 2.0 * np.pi * np.cumsum(f_inst, axis=0) / sr
        chug = sum((1.0 / h) * np.sin(h * phase + rng.uniform(0, 0.4, size=(1, channels))) for h in range(1, 12))
        mod = 0.55 + 0.45 * np.maximum(0.0, np.sin(phase))
        clatter = _unit_rms(_filt_stereo(make_mono_or_stereo(0.8), sr, "band", (220.0, 2400.0), 2)) * mod
        exhaust = _unit_rms(_filt_stereo(make_mono_or_stereo(0.9), sr, "low", 200.0, 2))
        return crop(0.60 * _unit_rms(chug) + 0.45 * clatter + 0.30 * exhaust)

    if kind == "people_talking":
        # Multi-speaker syllabic formant chatter with zero edge transient
        murmur = _unit_rms(_filt_stereo(make_mono_or_stereo(0.65), sr, "band", (300.0, 3400.0), 2))
        murmur_env = _unit_rms(_filt_stereo(make_mono_or_stereo(0.8), sr, "low", 5.5, 2))
        crowd = _unit_rms(murmur * np.exp(0.35 * murmur_env))
        voices = np.zeros((n_gen, channels), dtype=np.float64)
        for sp_idx in range(3):
            f0 = float(rng.uniform(110.0, 225.0))
            glottal = sum(
                (1.0 / h) * np.sin(2.0 * np.pi * (f0 * h) * t + rng.uniform(0.0, 2.0 * np.pi))
                for h in range(1, 7)
            )
            syll = 0.25 + 0.75 * np.maximum(
                0.0, np.sin(2.0 * np.pi * float(rng.uniform(3.2, 5.2)) * t + rng.uniform(0, 2 * np.pi))
            )
            gating = 0.25 + 0.75 * np.maximum(
                0.0, np.sin(2.0 * np.pi * float(rng.uniform(0.25, 0.55)) * t + sp_idx * 1.7)
            )
            burst = glottal * syll * gating + 0.30 * make_mono_or_stereo(0.75) * syll * gating
            voices += _unit_rms(_filt_stereo(burst, sr, "band", (320.0, 2800.0), 2))
        return crop(0.55 * crowd + 0.65 * _unit_rms(voices))

    if kind == "all_mixed":
        components = [
            synthesize_noise(sub, n, sr, channels, seed + offset * 97)
            for offset, sub in enumerate(("traffic", "pump", "air", "engine_pumping", "people_talking"), start=1)
        ]
        return _unit_rms(sum(components) / len(components))

    raise ValueError(f"Unknown noise scenario: {kind!r}")


def build_test_audio_suite(
    source_path: str | Path = DEFAULT_WHATSAPP_SOURCE,
    out_dir: str | Path = "test_audio",
    seed: int = 20261225,
) -> dict[str, Any]:
    """Generate clean_reference.wav plus 12 noisy 48 kHz 16-bit WAVs in out_dir."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    clean_raw, src_sr = decode_whatsapp_audio(source_path)
    clean = _resample_if_needed(clean_raw, src_sr, TARGET_SR)
    n_samples, n_channels = clean.shape
    active_rms = _active_signal_rms(clean, TARGET_SR)
    overall_rms = float(np.sqrt(np.mean(clean * clean)))
    clean_peak_before = float(np.max(np.abs(clean)))

    # Keep the original signal completely untouched during mixing
    pending: list[dict[str, Any]] = [
        {
            "filename": "clean_reference.wav",
            "id": "clean_reference",
            "scenario": "clean",
            "scenario_label": "Clean reference",
            "level": "clean",
            "snr_db": None,
            "description": "Original unmodified WhatsApp audio decoded to 48 kHz 16-bit WAV",
            "audio": clean.copy(),
        }
    ]

    for s_idx, sc in enumerate(SCENARIOS):
        for l_idx, (lvl_name, snr_db) in enumerate(SNR_LEVELS):
            noise_unit = synthesize_noise(
                sc.key, n_samples, TARGET_SR, n_channels, seed=seed + s_idx * 100 + l_idx * 10
            )
            noise_gain = active_rms / (10.0 ** (snr_db / 20.0))
            mixed = clean + noise_gain * noise_unit
            pending.append(
                {
                    "filename": f"{sc.key}_{lvl_name}_{int(snr_db)}db.wav",
                    "id": f"{sc.key}_{lvl_name}",
                    "scenario": sc.key,
                    "scenario_label": sc.title,
                    "level": lvl_name,
                    "snr_db": snr_db,
                    "description": f"{sc.title} ({lvl_name}, {int(snr_db)} dB SNR vs active signal)",
                    "audio": mixed,
                    "raw_peak": float(np.max(np.abs(mixed))),
                    "noise_rms": float(noise_gain),
                }
            )

    global_peak = max(float(np.max(np.abs(item["audio"]))) for item in pending)
    clipped = global_peak > MAX_PCM_PEAK
    shared_scale = (MAX_PCM_PEAK / global_peak) if clipped else 1.0
    attenuation_db = round(float(20.0 * np.log10(shared_scale)), 4)

    entries: list[dict[str, Any]] = []
    for item in pending:
        scaled = item["audio"] * shared_scale
        pcm = np.round(np.clip(scaled, -1.0, 1.0) * 32767.0).astype(np.int16)
        out_path = target_dir / item["filename"]
        sf.write(str(out_path), pcm, TARGET_SR, subtype="PCM_16")
        entries.append(
            {
                "filename": item["filename"],
                "id": item["id"],
                "scenario": item["scenario"],
                "scenario_label": item["scenario_label"],
                "level": item["level"],
                "snr_db": item["snr_db"],
                "description": item["description"],
                "sample_rate": TARGET_SR,
                "channels": n_channels,
                "frames": int(n_samples),
                "duration_s": round(n_samples / TARGET_SR, 4),
                "peak": round(float(np.max(np.abs(pcm)) / 32767.0), 6),
                "rms": round(float(np.sqrt(np.mean((pcm.astype(np.float64) / 32767.0) ** 2))), 6),
                "pre_scale_peak": round(float(item.get("raw_peak", clean_peak_before)), 6),
            }
        )

    manifest = {
        "source_file": Path(source_path).name,
        "source_sample_rate": src_sr,
        "target_sample_rate": TARGET_SR,
        "bit_depth": 16,
        "channels": n_channels,
        "duration_s": round(n_samples / TARGET_SR, 4),
        "clean_overall_rms": round(overall_rms, 6),
        "clean_active_rms": round(active_rms, 6),
        "clean_peak_before_scale": round(clean_peak_before, 6),
        "global_peak_before_scale": round(global_peak, 6),
        "anti_clip_applied": clipped,
        "shared_scale": round(shared_scale, 6),
        "shared_attenuation_db": attenuation_db,
        "recordings": entries,
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 48 kHz 16-bit noisy test recordings in test_audio/")
    parser.add_argument("--source", default=str(resolve_whatsapp_source()), help="Path to WhatsApp MPEG/audio file")
    parser.add_argument("--out", default="test_audio", help="Output folder")
    parser.add_argument("--seed", type=int, default=20261225, help="Deterministic noise seed")
    args = parser.parse_args()

    manifest = build_test_audio_suite(args.source, args.out, seed=args.seed)
    print(f"Wrote {len(manifest['recordings'])} 48 kHz 16-bit WAV files to {args.out}/")
    print(
        f"clean_peak_before={manifest['clean_peak_before_scale']} "
        f"global_peak_before={manifest['global_peak_before_scale']} "
        f"anti_clip_applied={manifest['anti_clip_applied']} "
        f"shared_scale={manifest['shared_scale']} ({manifest['shared_attenuation_db']} dB)"
    )
    for row in manifest["recordings"]:
        print(f"  {row['filename']:34s} peak={row['peak']:.4f} rms={row['rms']:.5f}")


if __name__ == "__main__":
    main()
