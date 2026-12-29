"""Generate a varied synthetic dataset: python scripts/make_dataset.py [--n 320] [--seed 0]."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from borewell.synthetic import (AMBIGUOUS_ECHO_SNR_DB, NOISE_TYPES, depth_band,  # noqa: E402
                                make_recording_full, save_recording)


def draw_params(i: int, rng: np.random.Generator) -> tuple[dict, list[str]]:
    """Parameters for recording i: dense 0.15-2.0 m shallow points plus 2.0-100.0 m bore points."""
    tags: list[str] = []
    r = rng.random()
    if r < 0.35:
        depth, _ = rng.uniform(0.15, 2.0), tags.append("bucket_shallow")
    elif r < 0.50:
        depth, _ = rng.uniform(2.0, 10.0), tags.append("shallow")
    elif r < 0.70:
        depth = rng.uniform(10.0, 35.0)
    else:
        depth = rng.uniform(35.0, 100.0)
    # per-bounce attenuation: half nominal (0.3-0.6), half weak (log-uniform 0.05-0.3)
    atten = float(rng.uniform(0.3, 0.6)) if rng.random() < 0.5 else float(np.exp(rng.uniform(np.log(0.05), np.log(0.3))))
    kw: dict = {"echo_atten": atten}
    if atten < 0.2:
        tags.append("weak_echo")
    if rng.random() < 0.08:
        kw["no_echo"] = True
        tags.append("no_echo")
    if rng.random() < 0.3:
        kw["false_events"] = True
        tags.append("false_events")
    snr = float(rng.uniform(-5, 30))
    if snr < 5:
        tags.append("low_snr")
    return dict(depth_m=float(depth), temp_c=float(rng.uniform(15, 35)), snr_db=snr,
                noise=NOISE_TYPES[i % len(NOISE_TYPES)], **kw), tags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--labels-dir", default=None, help="optional: write labels here (e.g. data/labels)")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    rows = []
    for i in range(a.n):
        p, tags = draw_params(i, rng)
        rid = f"rec_{i + 1:04d}"
        audio, meta, labels = make_recording_full(seed=a.seed * 100_000 + i + 1, **p)
        save_recording(a.out, rid, audio, meta, labels, a.labels_dir)
        echoes = [e for e in labels["events"] if e["type"] == "echo"]
        rows.append({"id": rid, "depth_m": meta["true_depth_m"], "depth_band": depth_band(p["depth_m"]),
                     "temp_c": round(p["temp_c"], 1), "noise": p["noise"],
                     "snr_db": round(p["snr_db"], 1),  # splash-window SNR (nominal)
                     "echo1_snr_db": echoes[0]["echo_snr_db"] if echoes else float("nan"),
                     "n_echo_labels": len(echoes),
                     "n_ambiguous_echoes": sum(e["echo_snr_db"] < AMBIGUOUS_ECHO_SNR_DB for e in echoes),
                     "tags": "|".join(tags)})
    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out) / "manifest.csv", index=False)
    print(f"wrote {len(df)} recordings to {a.out}")
    print(df.groupby("noise").size().to_string())
    print(df.groupby("depth_band").size().to_string())
    for t in ("weak_echo", "no_echo", "false_events", "low_snr"):
        print(f"{t:13s}{df['tags'].str.contains(t).sum()}")
    print("echo1_snr_db quantiles:", df["echo1_snr_db"].quantile([.1, .5, .9]).round(1).tolist())


if __name__ == "__main__":
    main()
