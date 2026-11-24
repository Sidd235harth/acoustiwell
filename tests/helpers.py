"""Shared helpers: synthetic recording -> pipeline.analyze -> relative depth error."""
from __future__ import annotations

from pathlib import Path

from borewell.synthetic import depth_band, make_recording_full, save_recording

TOL = 0.02          # Gate 2: within 2 % of true depth
PASS_FRAC = 0.90    # Gate 2: at least 90 % of recordings within TOL, per noise type
LOW_CONF = 0.30     # no_echo recordings must give depth None or confidence <= this
BAND_ORDER = ("shallow", "overlap", "mid", "deep")


def analyze_synthetic(tmp: Path, depth: float, temp: float, snr: float, noise: str,
                      seed: int, detector: str = "threshold", **kw):
    """Generate, save, analyze. Returns (result, meta, labels)."""
    from borewell.pipeline import analyze
    audio, meta, labels = make_recording_full(depth, temp, snr, noise, 16000, seed, **kw)
    rid = f"rec_{seed:05d}"
    save_recording(tmp, rid, audio, meta, labels)
    return analyze(tmp / f"{rid}.wav", tmp / f"{rid}.json", detector), meta, labels


def rel_err(result: dict, true_depth: float) -> float:
    """Relative depth error; inf when the pipeline returned no depth."""
    d = result.get("depth_m")
    return float("inf") if d is None else abs(d - true_depth) / true_depth


def first_echo_snr(labels: dict) -> float:
    e = [x for x in labels["events"] if x["type"] == "echo"]
    return e[0]["echo_snr_db"] if e else float("nan")


__all__ = ["analyze_synthetic", "rel_err", "first_echo_snr", "depth_band", "TOL",
           "PASS_FRAC", "LOW_CONF", "BAND_ORDER"]
