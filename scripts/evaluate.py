"""Evaluate the frozen detector on every saved synthetic recording."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.pipeline import analyze  # noqa: E402
from borewell.synthetic import depth_band  # noqa: E402


@dataclass(frozen=True)
class EvaluationRow:
    id: str
    true_depth_m: float
    depth_band: str
    noise: str
    echo1_snr_db: float | None
    estimate: float | None
    relative_error: float | None
    confidence: float
    flags: str


def _noise_type(meta: dict) -> str:
    match = re.search(r"(?:^|;\s*)noise=([^;]+)", str(meta.get("notes", "")))
    return match.group(1).strip() if match else str(meta.get("noise_condition", "unknown"))


def _first_echo_snr(labels_path: Path) -> float | None:
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    echoes = [event for event in labels.get("events", []) if event.get("type") == "echo"]
    if not echoes or "echo_snr_db" not in echoes[0]:
        return None
    return float(echoes[0]["echo_snr_db"])


def _classification(row: EvaluationRow) -> str:
    if row.estimate is None:
        return "no_estimate"
    if row.confidence <= 0.30:
        return "capped"
    if row.relative_error is not None and row.relative_error <= 0.02:
        return "correct"
    if row.confidence > 0.50:
        return "wrong_high_confidence"
    return "wrong_low_confidence"


def _snr_bin(value: float | None) -> str:
    if value is None:
        return "missing"
    if value >= 10:
        return ">=10 dB"
    if value >= 0:
        return "0 to 10 dB"
    return "<0 dB"


def _confidence_bin(confidence: float) -> str:
    if confidence <= 0.30:
        return "<=0.30"
    if confidence <= 0.50:
        return "(0.30,0.50]"
    if confidence <= 0.75:
        return "(0.50,0.75]"
    return "(0.75,1.00]"


def _proposed_range(depth_m: float) -> str:
    if depth_m < 10:
        return "<10 m (shallow stretch)"
    if depth_m < 15:
        return "10-15 m (transition)"
    return ">=15 m (proposed; guide confirmation pending)"


def evaluate_recordings(data_dir: Path) -> list[EvaluationRow]:
    meta_paths = sorted(path for path in data_dir.glob("rec_*.json")
                        if not path.name.endswith(".labels.json"))
    rows = []
    for meta_path in meta_paths:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        wav_path = data_dir / str(meta["wav"])
        labels_path = data_dir / f"{meta_path.stem}.labels.json"
        result = analyze(wav_path, meta_path)
        true_depth = float(meta["true_depth_m"])
        estimate = result["depth_m"]
        estimate = None if estimate is None else float(estimate)
        relative_error = None if estimate is None else abs(estimate - true_depth) / true_depth
        rows.append(EvaluationRow(
            id=str(meta["id"]), true_depth_m=true_depth, depth_band=depth_band(true_depth),
            noise=_noise_type(meta), echo1_snr_db=_first_echo_snr(labels_path),
            estimate=estimate, relative_error=relative_error,
            confidence=float(result["confidence"]), flags="|".join(result["flags"])))
    return rows


def write_csv(rows: list[EvaluationRow], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("id", "true_depth_m", "depth_band", "noise", "echo1_snr_db",
               "estimate", "relative_error", "confidence", "flags")
    with out_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "id": row.id, "true_depth_m": f"{row.true_depth_m:.6f}",
                "depth_band": row.depth_band, "noise": row.noise,
                "echo1_snr_db": "" if row.echo1_snr_db is None else f"{row.echo1_snr_db:.3f}",
                "estimate": "" if row.estimate is None else f"{row.estimate:.6f}",
                "relative_error": "" if row.relative_error is None else f"{row.relative_error:.6f}",
                "confidence": f"{row.confidence:.6f}", "flags": row.flags,
            })


def _print_group_summary(rows: list[EvaluationRow], title: str, key_fn) -> None:
    groups: dict[str, list[EvaluationRow]] = {}
    for row in rows:
        groups.setdefault(key_fn(row), []).append(row)
    print(f"\n{title}")
    print("group | n | correct | no_estimate | capped | wrong >0.50 | wrong 0.30-0.50 | answered accuracy")
    for key, group in sorted(groups.items()):
        counts: dict[str, int] = {}
        for row in group:
            label = _classification(row)
            counts[label] = counts.get(label, 0) + 1
        answered = counts.get("correct", 0) + counts.get("wrong_high_confidence", 0) + counts.get("wrong_low_confidence", 0)
        accuracy = f"{counts.get('correct', 0) / answered:.1%}" if answered else "n/a"
        print(f"{key} | {len(group)} | {counts.get('correct', 0)} | "
              f"{counts.get('no_estimate', 0)} | {counts.get('capped', 0)} | "
              f"{counts.get('wrong_high_confidence', 0)} | {counts.get('wrong_low_confidence', 0)} | {accuracy}")


def print_summary(rows: list[EvaluationRow]) -> None:
    solvable = [row for row in rows if row.true_depth_m >= 15 and
                row.echo1_snr_db is not None and row.echo1_snr_db >= 5 and
                "no_echo" not in row.flags.split("|")]
    solvable_ids = {row.id for row in solvable}
    robustness = [row for row in rows if row.id not in solvable_ids]
    _print_group_summary(solvable, "Solvable subset (depth >=15 m, first echo SNR >=5 dB, not no_echo)",
                         lambda row: "solvable")
    _print_group_summary(robustness, "Robustness remainder", lambda row: "remainder")
    _print_group_summary(rows, "Proposed supported range (not guide-approved)",
                         lambda row: _proposed_range(row.true_depth_m))
    _print_group_summary(rows, "By depth band", lambda row: row.depth_band)
    _print_group_summary(rows, "By noise type", lambda row: row.noise)
    _print_group_summary(rows, "By first echo SNR", lambda row: _snr_bin(row.echo1_snr_db))
    _print_group_summary(rows, "Accuracy by confidence bin", lambda row: _confidence_bin(row.confidence))
    bins: dict[str, list[EvaluationRow]] = {}
    for row in rows:
        bins.setdefault(_confidence_bin(row.confidence), []).append(row)
    print("\nconfidence bin | answered accuracy | answered n | capped/no estimate")
    for name, group in sorted(bins.items()):
        answered = [row for row in group if row.estimate is not None and row.confidence > 0.30]
        correct = sum(_classification(row) == "correct" for row in answered)
        accuracy = f"{correct / len(answered):.1%}" if answered else "n/a"
        print(f"{name} | {accuracy} | {len(answered)} | {len(group) - len(answered)}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data" / "synthetic")
    parser.add_argument("--out", type=Path, default=root / "results" / "synthetic_eval.csv")
    args = parser.parse_args()
    rows = evaluate_recordings(args.data)
    write_csv(rows, args.out)
    print(f"Evaluated {len(rows)} recordings from {args.data}")
    print(f"Wrote {args.out}")
    print_summary(rows)


if __name__ == "__main__":
    main()
