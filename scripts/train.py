"""Train the baseline RandomForest event detector and write models/rf_detector.joblib + results/compare.csv."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from borewell.dataset import (  # noqa: E402
    CLASSES,
    LABEL_TOL_S,
    frame_labels,
    list_recordings,
    split_recordings,
)
from borewell.detect_ml import (  # noqa: E402
    RandomForestEnsemble,
    cache_event_probabilities,
    detect_events_from_bundle,
)
from borewell.features import FEATURE_NAMES, frame_times, mfcc_flux_features, prepare  # noqa: E402
from borewell.io import load_wav  # noqa: E402
from borewell.pipeline import analyze_detailed  # noqa: E402
from borewell.synthetic import depth_band  # noqa: E402

AMBIGUOUS_ECHO_SNR_DB = 0.0
EVENT_MATCH_TOL_S = 0.030


def _build_training_arrays(
    recs: list[dict],
    ignore_ambiguous: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frame features and labels, marking ambiguous (<0 dB) echoes as -1."""
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for rec in recs:
        audio, sr = load_wav(rec["wav"])
        feats = mfcc_flux_features(prepare(audio, sr), sr)
        times = frame_times(len(feats), sr)
        events = json.loads(Path(rec["labels"]).read_text(encoding="utf-8"))["events"]
        clear_events = [
            ev
            for ev in events
            if ev["type"] == "splash" or not ignore_ambiguous or ev.get("echo_snr_db", 0.0) >= AMBIGUOUS_ECHO_SNR_DB
        ]
        y = frame_labels(clear_events, times, tol_s=LABEL_TOL_S)
        if ignore_ambiguous:
            ambig_events = [
                ev
                for ev in events
                if ev["type"] == "echo" and ev.get("echo_snr_db", 0.0) < AMBIGUOUS_ECHO_SNR_DB
            ]
            for ev in ambig_events:
                hit = (np.abs(times - ev["t_s"]) <= LABEL_TOL_S) & (y == 0)
                y[hit] = -1
        keep = y >= 0
        xs.append(feats[keep])
        ys.append(y[keep])
    return np.vstack(xs), np.concatenate(ys)


def _event_f1(pred_times: list[float], truth_times: list[float], tol_s: float = EVENT_MATCH_TOL_S) -> float:
    """Compute greedy one-to-one event F1 within tol_s."""
    if not pred_times and not truth_times:
        return 1.0
    if not pred_times or not truth_times:
        return 0.0
    used_truth: set[int] = set()
    tp = 0
    for pt in pred_times:
        best_idx = None
        best_err = tol_s + 1.0
        for ti, tt in enumerate(truth_times):
            if ti in used_truth:
                continue
            err = abs(pt - tt)
            if err <= tol_s and err < best_err:
                best_err = err
                best_idx = ti
        if best_idx is not None:
            used_truth.add(best_idx)
            tp += 1
    precision = tp / len(pred_times)
    recall = tp / len(truth_times)
    return 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def _tune_thresholds(
    model: RandomForestEnsemble,
    val_recs: list[dict],
) -> tuple[float, float, float, float]:
    """Sweep splash & echo probability thresholds on validation recordings for best event F1."""
    cached: list[tuple[np.ndarray, int, list[float], dict[str, Any]]] = []
    for rec in val_recs:
        audio, sr = load_wav(rec["wav"])
        labels = json.loads(Path(rec["labels"]).read_text(encoding="utf-8"))["events"]
        truth = [float(e["t_s"]) for e in labels if e["type"] in {"splash", "echo"}]
        cached.append((audio, sr, truth, cache_event_probabilities(audio, sr, model)))

    best_score = -1.0
    best_splash = 0.35
    best_echo = 0.30
    best_gap = 0.025
    for sp_th in (0.20, 0.30, 0.40, 0.50):
        for ec_th in (0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55):
            for min_gap_s in (0.015, 0.025, 0.05):
                bundle = {
                    "model": model,
                    "splash_threshold": sp_th,
                    "echo_threshold": ec_th,
                    "min_gap_s": min_gap_s,
                }
                scores = []
                for audio, sr, truth, event_cache in cached:
                    events, _ = detect_events_from_bundle(audio, sr, bundle, cache=event_cache)
                    pred_times = [ev.t_s for ev in events]
                    scores.append(_event_f1(pred_times, truth))
                mean_f1 = float(np.mean(scores))
                if mean_f1 > best_score:
                    best_score = mean_f1
                    best_splash = sp_th
                    best_echo = ec_th
                    best_gap = min_gap_s
    return best_splash, best_echo, best_gap, best_score


def evaluate_detector_on_split(
    recs: list[dict],
    detector: str,
    model_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate threshold or ml detector across recordings and return comparison rows."""
    rows: list[dict[str, Any]] = []
    for rec in recs:
        audio, sr = load_wav(rec["wav"])
        meta = dict(rec["meta"])
        labels = json.loads(Path(rec["labels"]).read_text(encoding="utf-8"))["events"]
        truth_times = [float(e["t_s"]) for e in labels if e["type"] in {"splash", "echo"}]
        has_echo_truth = any(e["type"] == "echo" for e in labels)

        detailed = analyze_detailed(
            audio,
            sr,
            meta,
            detector=detector,
            default_id=meta["id"],
            model_path=model_path,
        )
        res = detailed["result"]
        pred_times = [float(e["t_s"]) for e in detailed["events"]]
        f1 = _event_f1(pred_times, truth_times)

        true_depth = meta.get("true_depth_m")
        est_depth = res["depth_m"]
        if true_depth and est_depth is not None and has_echo_truth:
            depth_err_pct = 100.0 * abs(float(est_depth) - float(true_depth)) / float(true_depth)
            within_2pct = int(depth_err_pct <= 2.0)
        else:
            depth_err_pct = np.nan
            within_2pct = np.nan

        rows.append(
            {
                "id": meta["id"],
                "detector": detector,
                "noise_condition": meta["noise_condition"],
                "noise": meta.get("notes", "").split("noise=")[-1].split(";")[0] if "noise=" in meta.get("notes", "") else meta["noise_condition"],
                "depth_band": depth_band(float(true_depth)) if true_depth else "unknown",
                "has_echo": int(has_echo_truth),
                "true_depth_m": true_depth,
                "estimated_depth_m": None if est_depth is None else round(float(est_depth), 3),
                "depth_error_pct": None if np.isnan(depth_err_pct) else round(float(depth_err_pct), 3),
                "within_2pct": within_2pct,
                "event_f1": round(float(f1), 4),
                "confidence": round(float(res["confidence"]), 4),
                "echo_count": res["echo_count"],
                "flags": "|".join(res["flags"]),
            }
        )
    return rows


def train_and_evaluate(
    data_dir: str = "data",
    sources: tuple[str, ...] = ("synthetic",),
    model_out: Path = Path("models/rf_detector.joblib"),
    compare_out: Path = Path("results/compare.csv"),
    test_frac: float = 0.3,
    seed: int = 0,
) -> dict[str, Any]:
    """Train RandomForest on leak-free train split, tune thresholds, save model, and compare."""
    recs = list_recordings(data_dir=data_dir, sources=sources)
    if len(recs) < 10:
        raise RuntimeError(f"Need at least 10 labeled recordings in {data_dir}; found {len(recs)}")

    train_all, test_recs = split_recordings(recs, test_frac=test_frac, seed=seed)
    fit_recs, val_recs = split_recordings(train_all, test_frac=0.2, seed=seed + 42)

    X_fit, y_fit = _build_training_arrays(fit_recs, ignore_ambiguous=True)
    rf_val = RandomForestEnsemble(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
    )
    rf_val.fit(X_fit, y_fit)
    splash_th, echo_th, min_gap_s, val_f1 = _tune_thresholds(rf_val, val_recs)

    # Refit final model on the full training split with tuned thresholds
    X_train, y_train = _build_training_arrays(train_all, ignore_ambiguous=True)
    rf_final = RandomForestEnsemble(
        n_estimators=120,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
    )
    rf_final.fit(X_train, y_train)

    model_out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": rf_final,
        "feature_names": FEATURE_NAMES,
        "classes": CLASSES,
        "splash_threshold": splash_th,
        "echo_threshold": echo_th,
        "min_gap_s": min_gap_s,
        "metadata": {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "sources": list(sources),
            "n_train_recordings": len(train_all),
            "n_test_recordings": len(test_recs),
            "n_train_frames": int(len(y_train)),
            "val_event_f1": round(val_f1, 4),
            "seed": seed,
        },
    }
    joblib.dump(bundle, model_out, compress=3)

    rows = evaluate_detector_on_split(test_recs, "threshold") + evaluate_detector_on_split(
        test_recs, "ml", model_path=model_out
    )
    df = pd.DataFrame(rows)
    compare_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(compare_out, index=False)

    summary = (
        df.groupby("detector", as_index=False)
        .agg(
            n=("id", "count"),
            mean_event_f1=("event_f1", "mean"),
            median_depth_err_pct=("depth_error_pct", "median"),
            within_2pct_rate=("within_2pct", "mean"),
        )
        .round(4)
    )
    return {
        "model_path": str(model_out),
        "compare_path": str(compare_out),
        "splash_threshold": splash_th,
        "echo_threshold": echo_th,
        "min_gap_s": min_gap_s,
        "val_event_f1": val_f1,
        "summary": summary,
        "df": df,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=str(root / "data"))
    ap.add_argument("--sources", nargs="+", default=["synthetic"])
    ap.add_argument("--out-model", type=Path, default=root / "models" / "rf_detector.joblib")
    ap.add_argument("--out-compare", type=Path, default=root / "results" / "compare.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = train_and_evaluate(
        data_dir=args.data,
        sources=tuple(args.sources),
        model_out=args.out_model,
        compare_out=args.out_compare,
        seed=args.seed,
    )
    print(
        f"Saved model to {out['model_path']} "
        f"(splash_th={out['splash_threshold']}, echo_th={out['echo_threshold']}, "
        f"min_gap_s={out['min_gap_s']}, val_f1={out['val_event_f1']:.3f})"
    )
    print(f"Saved comparison CSV to {out['compare_path']}")
    print("\nHeld-out test summary:")
    print(out["summary"].to_string(index=False))
    df = out["df"]
    print("\nBy noise condition:")
    print(
        df.groupby(["detector", "noise_condition"])
        .agg(mean_event_f1=("event_f1", "mean"), median_depth_err_pct=("depth_error_pct", "median"))
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    main()
