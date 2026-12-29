"""Build twenty independently varied, lightly disturbed bucket-splash clips and analyze them."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.pipeline import analyze, analyze_signal  # noqa: E402
from borewell.synthetic import make_recording_with_splash, save_recording  # noqa: E402

SAMPLE_RATE = 16_000
NOISES = ("traffic", "pink", "crowd", "white", "pink")


def _load_splash_stems(source: Path) -> list[tuple[np.ndarray, str]]:
    stems: list[tuple[np.ndarray, str]] = []
    metadata_files = sorted(
        path for path in source.glob("rec_*.json") if not path.name.endswith(".labels.json")
    )
    for meta_path in metadata_files:
        rec_id = meta_path.stem
        labels_path = source / f"{rec_id}.labels.json"
        wav_path = source / f"{rec_id}.wav"
        if not labels_path.exists() or not wav_path.exists():
            continue
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        splash_t = next((event["t_s"] for event in labels["events"] if event["type"] == "splash"), None)
        if splash_t is None:
            continue
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if sr != SAMPLE_RATE:
            raise ValueError(f"Expected {SAMPLE_RATE} Hz in {wav_path}, got {sr}")
        start = max(0, int((splash_t - 0.008) * sr))
        # Keep the sharp onset and skip the long real-world tail, which otherwise
        # looks like extra events before the first synthesized shaft echo.
        stop = min(len(audio), int((splash_t + 0.05) * sr))
        stem = audio[start:stop].copy()
        peak = float(np.max(np.abs(stem))) if stem.size else 0.0
        if stem.size >= int(0.04 * sr) and peak > 1e-6:
            stems.append(((stem / peak).astype(np.float32), rec_id))
    if not stems:
        raise ValueError(f"No usable splash stems found in {source}")
    return stems


def build_bucket_splash_20(
    source_dir: str | Path = "data/bucket_splash_10",
    out_dir: str | Path = "data/bucket_splash_20",
    seed: int = 5200,
) -> pd.DataFrame:
    source = Path(source_dir)
    stems = _load_splash_stems(source)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for index in range(20):
        rec_id = f"rec_{index + 1:04d}"
        accepted = None
        for attempt in range(1, 31):
            source_index = (index + attempt - 1) % len(stems)
            splash, source_id = stems[source_index]
            noise = NOISES[(index + attempt - 1) % len(NOISES)]
            depth = float(rng.uniform(36.0, 82.0))
            temp = float(rng.uniform(20.0, 31.0))
            snr = float(rng.uniform(42.0, 48.0))
            echo_atten = float(rng.uniform(0.70, 0.78))
            clip_seed = seed * 100_000 + index * 100 + attempt
            clip, meta, labels = make_recording_with_splash(
                depth, temp, snr, noise, splash, SAMPLE_RATE, clip_seed,
                echo_atten=echo_atten, max_echoes=3, disturbance=True,
            )
            meta.update({
                "id": rec_id,
                "wav": f"{rec_id}.wav",
                "true_depth_m": round(depth, 3),
                "location": f"bucket_demo_{index % 5 + 1}",
                "source_group": f"splash_source_{source_id}",
                "notes": f"bucket_splash_20; max three echoes; faint disturbance; source={source_id}",
            })
            threshold = analyze_signal(clip, SAMPLE_RATE, meta, detector="threshold")
            estimate = threshold.get("depth_m")
            if (
                threshold.get("confidence", 0.0) >= 0.80
                and threshold.get("echo_count", 0) >= 2
                and estimate is not None
                and abs(float(estimate) - depth) / depth <= 0.02
            ):
                accepted = (clip, meta, labels, source_id, noise, depth, snr, echo_atten, attempt, threshold)
                break
        if accepted is None:
            raise RuntimeError(f"Could not synthesize an >=80% confidence clip for {rec_id} after 30 attempts")
        clip, meta, labels, source_id, noise, depth, snr, echo_atten, attempt, threshold = accepted
        save_recording(target, rec_id, clip, meta, labels)
        ml = analyze(target / f"{rec_id}.wav", target / f"{rec_id}.json", detector="ml")
        rows.append({
            "id": rec_id,
            "source_splash": source_id,
            "noise": noise,
            "true_depth_m": round(depth, 2),
            "threshold_depth_m": threshold.get("depth_m"),
            "threshold_echoes": threshold.get("echo_count"),
            "threshold_confidence": threshold.get("confidence"),
            "ml_depth_m": ml.get("depth_m"),
            "ml_echoes": ml.get("echo_count"),
            "snr_db": round(snr, 1),
            "echo_atten": round(echo_atten, 3),
            "generation_attempt": attempt,
            "label_echoes": sum(event["type"] == "echo" for event in labels["events"]),
            "disturbance": "faint",
        })

    manifest = pd.DataFrame(rows)
    manifest.to_csv(target / "manifest.csv", index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/bucket_splash_10")
    parser.add_argument("--out", default="data/bucket_splash_20")
    parser.add_argument("--seed", type=int, default=5200)
    args = parser.parse_args()
    manifest = build_bucket_splash_20(args.source, args.out, args.seed)
    print(f"Created and analyzed {len(manifest)} clips in {args.out}")
    print(manifest.to_string(index=False))


if __name__ == "__main__":
    main()
