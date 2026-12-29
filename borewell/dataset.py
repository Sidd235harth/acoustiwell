"""Frame-labelled dataset from data/raw + data/synthetic. Splits by recording/location."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from borewell.features import frame_times, mfcc_flux_features, prepare
from borewell.io import load_wav

CLASSES = {"noise": 0, "splash": 1, "echo": 2}
LABEL_TOL_S = 0.024          # onset-only: frame centre within this of an event time
CLASS_WEIGHT = "balanced_subsample"   # pass to RandomForestClassifier


def list_recordings(data_dir: str = "data", sources=("raw", "synthetic")) -> list[dict]:
    recs = []
    for src in sources:
        source_dir = Path(data_dir, src)
        for jp in sorted(source_dir.glob("rec_*.json")):
            if jp.name.endswith(".labels.json"):
                continue
            meta = json.loads(jp.read_text())
            lab = Path(data_dir, "labels", f"{meta['id']}.labels.json")
            if not lab.exists():
                lab = jp.with_name(f"{meta['id']}.labels.json")
            if not lab.exists():
                continue
            # Keep equal recording IDs from separate curated sets in separate split groups.
            if not meta.get("source_group"):
                meta["source_group"] = f"{source_dir.name}:{group_key(meta)}"
            recs.append({"meta": meta, "wav": str(jp.with_name(meta["wav"])),
                         "labels": str(lab)})
    return recs


def group_key(meta: dict) -> str:
    """Split group. Real: location (drops from one pipe stay together). Synthetic: id.
    A real recording without a location is an error, never a silent per-id group."""
    if meta.get("source_group"):
        return str(meta["source_group"])
    if meta["source"] != "real":
        return meta["id"]
    loc = (meta.get("location") or "").strip().lower()
    if not loc:
        raise ValueError(f"{meta['id']}: real recording has empty 'location'; "
                         "set it in the json (needed for a leak-free split)")
    return loc


def frame_labels(events: list[dict], times: np.ndarray, tol_s: float = LABEL_TOL_S) -> np.ndarray:
    y = np.zeros(len(times), dtype=np.int64)
    best = np.full(len(times), np.inf)
    for ev in events:
        d = np.abs(times - ev["t_s"])
        hit = (d <= tol_s) & (d < best)
        # Faint handling/room disturbances are background for splash/echo detection.
        y[hit] = CLASSES.get(ev["type"], CLASSES["noise"])
        best[hit] = d[hit]
    return y


def split_recordings(recs: list[dict], test_frac: float = 0.3, seed: int = 0):
    groups = sorted({group_key(r["meta"]) for r in recs})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_test = max(1, int(round(len(groups) * test_frac))) if len(groups) > 1 else 0
    test_g = set(groups[:n_test])
    train = [r for r in recs if group_key(r["meta"]) not in test_g]
    test = [r for r in recs if group_key(r["meta"]) in test_g]
    return train, test


def recording_xy(rec: dict, x: np.ndarray | None = None):
    """Features and frame labels for one recording (x overrides the wav, for augmentation)."""
    if x is None:
        x, sr = load_wav(rec["wav"])
    else:
        sr = rec["meta"]["sample_rate"]
    feats = mfcc_flux_features(prepare(x, sr), sr)   # prepare() checks length and rate
    events = json.loads(Path(rec["labels"]).read_text())["events"]
    return feats, frame_labels(events, frame_times(len(feats), sr))


def build_xy(recs: list[dict]):
    """Stack all recordings -> X, y, groups (recording id per frame)."""
    xs, ys, gs = [], [], []
    for r in recs:
        f, y = recording_xy(r)
        xs.append(f); ys.append(y); gs.append(np.full(len(y), r["meta"]["id"]))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(gs)


def subsample_negatives(X: np.ndarray, y: np.ndarray, ratio: float = 10.0, seed: int = 0):
    """Optional: keep all splash/echo frames and at most ratio x as many noise frames.
    Training set only. Shifts probabilities upward, so tune the peak threshold on
    held-out data, not at 0.5."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y != 0)
    neg = np.flatnonzero(y == 0)
    keep_neg = rng.choice(neg, size=min(len(neg), int(ratio * max(len(pos), 1))), replace=False)
    idx = np.sort(np.concatenate([pos, keep_neg]))
    return X[idx], y[idx]
