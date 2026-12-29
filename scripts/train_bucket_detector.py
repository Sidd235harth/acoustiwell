"""Train a splash-only detector from the repository's bucket splash recordings."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from borewell.dataset import CLASSES, frame_labels, split_recordings  # noqa: E402
from borewell.detect_ml import RandomForestEnsemble, detect_events_from_bundle  # noqa: E402
from borewell.features import FEATURE_NAMES, frame_times, mfcc_flux_features, prepare  # noqa: E402
from borewell.io import load_wav  # noqa: E402


def _bucket_recordings() -> list[dict]:
    recordings: list[dict] = []
    for folder_name in ("bucket_splash_10", "bucket_splash_20"):
        folder = ROOT / "data" / folder_name
        for meta_path in sorted(folder.glob("rec_*.json")):
            if meta_path.name.endswith(".labels.json"):
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            labels_path = meta_path.with_name(f"{meta['id']}.labels.json")
            if not labels_path.exists():
                continue
            labels = json.loads(labels_path.read_text(encoding="utf-8"))
            splash = [event for event in labels.get("events", []) if event.get("type") == "splash"]
            if not splash:
                continue
            source_group = meta.get("source_group") or f"{folder_name}:{meta.get('location', meta['id'])}"
            recordings.append({
                "meta": {**meta, "source_group": source_group},
                "wav": str(folder / meta["wav"]),
                "labels": str(labels_path),
            })
    return recordings


def _arrays(recordings: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    feature_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    for recording in recordings:
        audio, sr = load_wav(recording["wav"])
        features = mfcc_flux_features(prepare(audio, sr), sr)
        times = frame_times(len(features), sr)
        all_events = json.loads(Path(recording["labels"]).read_text(encoding="utf-8"))["events"]
        splash_only = [event for event in all_events if event.get("type") == "splash"]
        feature_rows.append(features)
        label_rows.append(frame_labels(splash_only, times))
    if not feature_rows:
        raise RuntimeError("No labelled bucket splash recordings were found.")
    return np.vstack(feature_rows), np.concatenate(label_rows)


def train_bucket_detector(seed: int = 37) -> dict:
    recordings = _bucket_recordings()
    if len(recordings) < 10:
        raise RuntimeError(f"Need at least 10 bucket splash recordings; found {len(recordings)}")
    train_records, test_records = split_recordings(recordings, test_frac=0.25, seed=seed)
    fit_records, val_records = split_recordings(train_records, test_frac=0.20, seed=seed + 1)
    x_fit, y_fit = _arrays(fit_records)
    if not {0, 1}.issubset(set(np.unique(y_fit))):
        raise RuntimeError("Bucket training split must contain both noise and splash frames.")

    model = RandomForestEnsemble(
        n_estimators=120,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
    ).fit(x_fit, y_fit)

    best_threshold, best_f1 = 0.35, -1.0
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        bundle = {"model": model, "splash_threshold": threshold, "echo_threshold": 1.1, "min_gap_s": 0.05}
        matched = total_pred = total_truth = 0
        for recording in val_records:
            audio, sr = load_wav(recording["wav"])
            labels = json.loads(Path(recording["labels"]).read_text(encoding="utf-8"))["events"]
            truth = next(float(event["t_s"]) for event in labels if event.get("type") == "splash")
            events, _ = detect_events_from_bundle(audio, sr, bundle)
            predictions = [event.t_s for event in events if event.type == "splash"]
            total_pred += len(predictions)
            total_truth += 1
            matched += int(bool(predictions) and min(abs(t - truth) for t in predictions) <= 0.05)
        precision = matched / total_pred if total_pred else 0.0
        recall = matched / total_truth if total_truth else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = threshold, f1

    x_train, y_train = _arrays(train_records)
    final_model = RandomForestEnsemble(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
    ).fit(x_train, y_train)
    model_path = ROOT / "models" / "rf_detector.joblib"
    time_offsets: list[float] = []
    provisional = {"model": final_model, "splash_threshold": best_threshold, "echo_threshold": 1.1, "min_gap_s": 0.05}
    for recording in val_records:
        audio, sr = load_wav(recording["wav"])
        labels = json.loads(Path(recording["labels"]).read_text(encoding="utf-8"))["events"]
        truth = next(float(event["t_s"]) for event in labels if event.get("type") == "splash")
        events, _ = detect_events_from_bundle(audio, sr, provisional)
        if events:
            time_offsets.append(events[0].t_s - truth)
    splash_time_offset_s = float(np.median(time_offsets)) if time_offsets else 0.0
    bundle = {
        "model": final_model,
        "feature_names": FEATURE_NAMES,
        "classes": {"noise": CLASSES["noise"], "splash": CLASSES["splash"]},
        "splash_threshold": best_threshold,
        "echo_threshold": 1.1,
        "min_gap_s": 0.05,
        "splash_time_offset_s": splash_time_offset_s,
        "metadata": {
            "task": "bucket splash detection only; no echo class",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "training_recordings": len(train_records),
            "heldout_recordings": len(test_records),
            "source_folders": ["data/bucket_splash_10", "data/bucket_splash_20"],
            "validation_splash_f1": round(best_f1, 4),
            "splash_time_offset_s": round(splash_time_offset_s, 6),
            "seed": seed,
        },
    }
    joblib.dump(bundle, model_path, compress=3)

    matched_test = 0
    predictions_test = 0
    test_rows: list[dict] = []
    for recording in test_records:
        audio, sr = load_wav(recording["wav"])
        labels = json.loads(Path(recording["labels"]).read_text(encoding="utf-8"))["events"]
        truth = next(float(event["t_s"]) for event in labels if event.get("type") == "splash")
        events, _ = detect_events_from_bundle(audio, sr, bundle)
        predictions = [event.t_s for event in events if event.type == "splash"]
        predictions_test += len(predictions)
        matched = int(bool(predictions) and min(abs(t - truth) for t in predictions) <= 0.05)
        matched_test += matched
        test_rows.append({
            "id": recording["meta"]["id"],
            "detector": "ml_splash_only",
            "noise_condition": recording["meta"].get("noise_condition", "unknown"),
            "depth_band": "bucket",
            "has_echo": 0,
            "true_depth_m": None,
            "estimated_depth_m": None,
            "depth_error_pct": None,
            "within_2pct": None,
            "event_f1": float(matched),
            "confidence": float(events[0].strength) if events else 0.0,
            "echo_count": 0,
            "flags": "splash_only",
        })
    precision_test = matched_test / predictions_test if predictions_test else 0.0
    recall_test = matched_test / len(test_records) if test_records else 0.0
    f1_test = 2 * precision_test * recall_test / (precision_test + recall_test) if precision_test + recall_test else 0.0
    report = {
        "model_path": model_path,
        "recordings": len(recordings),
        "train_recordings": len(train_records),
        "heldout_recordings": len(test_records),
        "splash_threshold": best_threshold,
        "validation_f1": best_f1,
        "heldout_f1": f1_test,
        "heldout_recall": recall_test,
        "classes": list(final_model.classes_),
    }
    comparison_path = ROOT / "results" / "compare.csv"
    import pandas as pd
    pd.DataFrame(test_rows).to_csv(comparison_path, index=False)
    report["comparison_path"] = comparison_path
    report_path = ROOT / "results" / "bucket_demo_detector.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(train_bucket_detector(), indent=2, default=str))
