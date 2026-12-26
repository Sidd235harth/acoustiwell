"""Generate clean, verified splash + multi-echo WAV recordings into data/demo/."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.pipeline import analyze  # noqa: E402
from borewell.synthetic import depth_band, make_recording_full, save_recording  # noqa: E402

SAMPLE_RATE_HZ = 16000


@dataclass(frozen=True)
class DemoSpec:
    """Deterministic specification for one crisp splash + multi-echo recording."""

    rec_id: str
    depth_m: float
    temp_c: float
    snr_db: float
    noise: str
    echo_atten: float
    seed: int
    location: str
    summary: str


DEFAULT_DEMO_SPECS: tuple[DemoSpec, ...] = (
    DemoSpec("rec_0001", 25.0, 26.0, 28.0, "white", 0.58, 9101, "demo_site_a", "Quiet borewell drop"),
    DemoSpec("rec_0002", 42.0, 27.0, 28.0, "white", 0.60, 9102, "demo_site_b", "Site B drop #1 (quiet)"),
    DemoSpec("rec_0003", 42.0, 27.5, 26.0, "crowd", 0.58, 9103, "demo_site_b", "Site B drop #2 (crowd)"),
    DemoSpec("rec_0004", 42.0, 28.0, 27.0, "pump", 0.60, 9104, "demo_site_b", "Site B drop #3 (50 Hz pump)"),
    DemoSpec("rec_0005", 58.0, 25.0, 29.0, "pink", 0.62, 9105, "demo_site_c", "Clear slow multi-echo borewell"),
    DemoSpec("rec_0006", 75.0, 30.0, 27.0, "traffic", 0.60, 9106, "demo_site_d", "Roadside borewell (traffic noise)"),
    DemoSpec("rec_0007", 92.0, 29.0, 28.0, "white", 0.60, 9107, "demo_site_e", "Deep borewell drop"),
    DemoSpec("rec_0008", 105.0, 32.0, 28.0, "pink", 0.60, 9108, "demo_site_f", "Warm deep borewell drop"),
    DemoSpec("rec_0009", 18.0, 24.0, 28.0, "white", 0.58, 9202, "demo_site_g", "Fast-echo borewell drop"),
    DemoSpec("rec_0010", 35.0, 22.0, 26.0, "crowd", 0.58, 9110, "demo_site_h", "Moderate borewell drop (crowd)"),
)


def build_demo_recordings(
    out_dir: str | Path = "data/demo",
    specs: tuple[DemoSpec, ...] = DEFAULT_DEMO_SPECS,
    include_true_depth: bool = False,
) -> list[dict[str, Any]]:
    """Generate splash + multi-echo WAV/JSON/labels files without leaking true depth unless requested."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for spec in specs:
        audio, meta, labels = make_recording_full(
            depth_m=spec.depth_m,
            temp_c=spec.temp_c,
            snr_db=spec.snr_db,
            noise=spec.noise,
            sr=SAMPLE_RATE_HZ,
            seed=spec.seed,
            echo_atten=spec.echo_atten,
            no_echo=False,
            false_events=False,
        )
        meta["id"] = spec.rec_id
        meta["wav"] = f"{spec.rec_id}.wav"
        meta["location"] = spec.location
        if not include_true_depth:
            meta["true_depth_m"] = None
        meta["notes"] = f"{spec.summary}; {meta['notes']}"
        save_recording(target_dir, spec.rec_id, audio, meta, labels)

        wav_path = target_dir / f"{spec.rec_id}.wav"
        meta_path = target_dir / f"{spec.rec_id}.json"
        res_thresh = analyze(wav_path, meta_path, detector="threshold")
        res_ml = analyze(wav_path, meta_path, detector="ml")

        echoes = [ev for ev in labels["events"] if ev["type"] == "echo"]
        row: dict[str, Any] = {
            "id": spec.rec_id,
            "location": spec.location,
            "depth_band": depth_band(spec.depth_m),
            "temp_c": spec.temp_c,
            "noise": spec.noise,
            "snr_db": spec.snr_db,
            "splash_t_s": labels["events"][0]["t_s"],
            "label_echo_count": len(echoes),
            "echo1_snr_db": echoes[0]["echo_snr_db"] if echoes else None,
            "threshold_depth_m": (
                round(float(res_thresh["depth_m"]), 3) if res_thresh["depth_m"] is not None else None
            ),
            "threshold_echoes": res_thresh["echo_count"],
            "threshold_conf": round(float(res_thresh["confidence"]), 3),
            "ml_depth_m": round(float(res_ml["depth_m"]), 3) if res_ml["depth_m"] is not None else None,
            "ml_echoes": res_ml["echo_count"],
            "ml_conf": round(float(res_ml["confidence"]), 3),
        }
        if include_true_depth:
            row["true_depth_m"] = round(float(spec.depth_m), 3)
        rows.append(row)

    pd.DataFrame(rows).to_csv(target_dir / "manifest.csv", index=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate clean splash + multi-echo demo recordings")
    parser.add_argument("--out", default="data/demo", help="Output directory for demo WAV/JSON/labels")
    parser.add_argument(
        "--with-true-depth",
        action="store_true",
        help="Include true_depth_m in metadata JSON (omitted by default for blind estimation).",
    )
    args = parser.parse_args()

    rows = build_demo_recordings(args.out, include_true_depth=args.with_true_depth)
    df = pd.DataFrame(rows)
    print(f"Generated {len(rows)} blind splash+echo recordings in {args.out}:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
