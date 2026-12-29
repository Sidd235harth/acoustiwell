"""Build a separate nominal synthetic set using a user-supplied splash sample."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.synthetic import NOISE_TYPES, make_recording_with_splash, save_recording

SAMPLE_RATE = 16_000
SPLASH_SECONDS = 0.3


def _vlc_path() -> str:
    candidates = [shutil.which("vlc"), r"C:\Program Files\VideoLAN\VLC\vlc.exe"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("VLC is required to decode a non-WAV source file")


def _read_source(source: Path) -> tuple[np.ndarray, int]:
    if source.suffix.lower() == ".wav":
        return sf.read(source, dtype="float32", always_2d=False)
    with tempfile.TemporaryDirectory() as folder:
        decoded = Path(folder) / "decoded.wav"
        output = f"#transcode{{acodec=s16l,channels=1,samplerate={SAMPLE_RATE}}}:std{{access=file,mux=wav,dst={decoded}}}"
        subprocess.run([_vlc_path(), "--ignore-config", "-I", "dummy", "--no-video",
                        "--play-and-exit", "--sout", output, str(source), "vlc://quit"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return sf.read(decoded, dtype="float32", always_2d=False)


def _mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2:
        samples = np.mean(samples, axis=1, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        factor = gcd(sample_rate, SAMPLE_RATE)
        samples = resample_poly(samples, SAMPLE_RATE // factor, sample_rate // factor).astype(np.float32)
    if samples.size < int(0.1 * SAMPLE_RATE) or not np.all(np.isfinite(samples)):
        raise ValueError("source audio is too short or contains invalid samples")
    return samples - float(np.mean(samples))


def _extract_splash(audio: np.ndarray) -> tuple[np.ndarray, float]:
    frame = int(0.01 * SAMPLE_RATE)
    frame_count = len(audio) // frame
    energy = np.mean(audio[:frame_count * frame].reshape(frame_count, frame) ** 2, axis=1)
    peak_frame = int(np.argmax(energy))
    start = max(0, peak_frame * frame - int(0.025 * SAMPLE_RATE))
    end = start + int(SPLASH_SECONDS * SAMPLE_RATE)
    sample = audio[start:min(end, len(audio))]
    if len(sample) < int(0.1 * SAMPLE_RATE):
        raise ValueError("could not extract a usable 300 ms splash sample")
    if len(sample) < end - start:
        sample = np.pad(sample, (0, end - start - len(sample)))
    peak = float(np.max(np.abs(sample)))
    if peak <= 1e-8:
        raise ValueError("selected splash sample is silent")
    return (sample / peak).astype(np.float32), start / SAMPLE_RATE


def build_dataset(source: Path, output: Path, n: int, seed: int) -> dict:
    decoded, sample_rate = _read_source(source)
    audio_source = _mono_16k(decoded, sample_rate)
    splash, crop_start_s = _extract_splash(audio_source)
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=False)
    manifest_rows = []
    for i in range(n):
        noise = NOISE_TYPES[i % len(NOISE_TYPES)]
        depth = float(rng.uniform(35.0, 100.0))
        temp_c = float(rng.uniform(20.0, 30.0))
        snr_db = float(rng.uniform(28.0, 30.0))
        echo_atten = float(rng.uniform(0.50, 0.60))
        recording_seed = seed * 100_000 + i + 1
        audio, meta, labels = make_recording_with_splash(
            depth, temp_c, snr_db, noise, splash, SAMPLE_RATE, recording_seed,
            echo_atten=echo_atten)
        rec_id = f"rec_{i + 1:04d}"
        save_recording(output, rec_id, audio, meta, labels)
        manifest_rows.append({
            "id": rec_id, "depth_m": meta["true_depth_m"], "temp_c": round(temp_c, 2),
            "noise": noise, "snr_db": round(snr_db, 2),
            "echo_atten": round(echo_atten, 3), "source": "synthetic_from_user_sample",
        })
    (output / "manifest.csv").write_text(
        "id,depth_m,temp_c,noise,snr_db,echo_atten,source\n" +
        "".join(",".join(str(row[key]) for key in row) + "\n" for row in manifest_rows),
        encoding="utf-8")
    details = {
        "profile": "user-splash nominal synthetic benchmark v1",
        "count": n,
        "seed": seed,
        "sample_rate_hz": SAMPLE_RATE,
        "splash_crop_start_s": round(crop_start_s, 4),
        "splash_crop_duration_s": SPLASH_SECONDS,
        "source_kind": "user-provided audio sample, cropped at its highest 10 ms RMS frame",
        "depth_range_m": [35.0, 100.0],
        "snr_range_db": [28.0, 30.0],
        "noise_types": list(NOISE_TYPES),
        "no_echo_cases": 0,
        "note": "Separate controlled benchmark; it does not replace the seed-1 holdout.",
    }
    (output / "benchmark.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="user-provided MP4 or WAV audio")
    parser.add_argument("--out", type=Path, default=Path("data/user_splash_nominal_320"))
    parser.add_argument("--n", type=int, default=320)
    parser.add_argument("--seed", type=int, default=2)
    args = parser.parse_args()
    details = build_dataset(args.source, args.out, args.n, args.seed)
    print(json.dumps(details, indent=2))
    print(f"wrote {args.n} recordings to {args.out}")


if __name__ == "__main__":
    main()
