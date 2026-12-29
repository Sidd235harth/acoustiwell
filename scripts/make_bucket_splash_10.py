"""Create a 10-clip bucket-splash demo with three echoes and mild disturbance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.synthetic import make_recording_with_splash, save_recording  # noqa: E402

SAMPLE_RATE = 16_000
NOISE_BY_SCENARIO = {
    "quiet": "pink",
    "traffic": "traffic",
    "pump": "pump",
    "crowd": "crowd",
    "other": "pink",
    "pump_sound": "pump",
    "air": "pink",
    "engine_pumping": "pump",
    "people_talking": "crowd",
}


def build_bucket_splash_10(
    source_dir: str | Path = "data/bucket_splash_10",
    out_dir: str | Path = "data/bucket_splash_10_updated",
    seed: int = 4100,
) -> pd.DataFrame:
    """Reuse the first real splash burst and generate ten lighter-echo clips."""
    source = Path(source_dir)
    first_meta = json.loads((source / "rec_0001.json").read_text(encoding="utf-8"))
    first_labels = json.loads((source / "rec_0001.labels.json").read_text(encoding="utf-8"))
    first_splash = next(event["t_s"] for event in first_labels["events"] if event["type"] == "splash")
    audio, sample_rate = sf.read(source / "rec_0001.wav", dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    start = int(first_splash * sample_rate)
    stop = min(len(audio), start + int(0.14 * sample_rate))
    splash = audio[start:stop]
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz source audio, got {sample_rate}")
    if len(splash) < int(0.10 * SAMPLE_RATE) or np.max(np.abs(splash)) < 1e-6:
        raise ValueError("Could not extract a usable splash from rec_0001.wav")
    splash = splash / np.max(np.abs(splash))

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    existing = sorted(path for path in source.glob("rec_*.json") if not path.name.endswith(".labels.json"))
    for index in range(10):
        base_meta = json.loads(existing[index].read_text(encoding="utf-8"))
        scenario = str(base_meta.get("location", "bucket_well"))
        noise = NOISE_BY_SCENARIO.get(str(base_meta.get("noise_condition", "quiet")), "pink")
        depth = float(rng.uniform(36.0, 82.0))
        temp = float(rng.uniform(21.0, 30.0))
        snr = float(rng.uniform(24.0, 28.0))
        clip_seed = seed * 100 + index + 1
        clip, meta, labels = make_recording_with_splash(
            depth, temp, snr, noise, splash, SAMPLE_RATE, clip_seed,
            echo_atten=0.48, max_echoes=3, disturbance=True,
        )
        rec_id = f"rec_{index + 1:04d}"
        meta.update({
            "id": rec_id,
            "wav": f"{rec_id}.wav",
            "true_depth_m": None,
            "location": scenario,
            "notes": f"bucket_splash_demo_v2; three echoes; faint disturbance; source={first_meta['id']}",
        })
        save_recording(target, rec_id, clip, meta, labels)
        echo_count = sum(event["type"] == "echo" for event in labels["events"])
        rows.append({
            "id": rec_id,
            "location": scenario,
            "noise": noise,
            "snr_db": round(snr, 1),
            "splash_t_s": labels["events"][0]["t_s"],
            "echo_count": echo_count,
            "disturbance": "faint" if any(e["type"] == "disturbance" for e in labels["events"]) else "none",
        })
    manifest = pd.DataFrame(rows)
    manifest.to_csv(target / "manifest.csv", index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/bucket_splash_10", help="Existing bucket splash recordings")
    parser.add_argument("--out", default="data/bucket_splash_10_updated", help="Updated output directory")
    parser.add_argument("--seed", type=int, default=4100)
    args = parser.parse_args()
    result = build_bucket_splash_10(args.source, args.out, args.seed)
    print(f"Created 10 clips in {args.out}")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
