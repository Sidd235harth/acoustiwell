"""Synthetic recording -> pipeline.analyze -> depth. Gate 2 pass rule and SNR breakdown report.

Run with `pytest -s tests/test_roundtrip.py` to see the tables. Results are stratified by depth
band and show BOTH the splash-window SNR (nominal) and the first-echo SNR (what detection sees).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from borewell.synthetic import NOISE_TYPES
from helpers import (BAND_ORDER, PASS_FRAC, TOL, analyze_synthetic, depth_band,
                     first_echo_snr, rel_err)

pytest.importorskip("borewell.pipeline")
BAND_RANGES = {"shallow": (5, 10), "overlap": (10, 35), "mid": (35, 100), "deep": (100, 120)}
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def _run(tmp: Path, noise: str, snr: float, seed: int, band: str, detector: str = "threshold",
         atten: float | None = None) -> dict:
    rng = np.random.default_rng(seed)
    d = float(rng.uniform(*BAND_RANGES[band]))
    kw = {"echo_atten": atten if atten is not None else float(rng.uniform(0.4, 0.6))}
    res, meta, labels = analyze_synthetic(tmp, d, float(rng.uniform(15, 35)), snr, noise,
                                          seed, detector, **kw)
    return {"noise": noise, "band": depth_band(d), "snr_db": snr, "echo1_snr_db": first_echo_snr(labels),
            "err": rel_err(res, d), "confidence": res["confidence"]}


def test_gate2_nominal_per_noise_type(tmp_path):
    """Gate 2: >= 90 % of nominal recordings within 2 % of true depth, per noise type.

    Nominal = splash SNR 20-30 dB, per-bounce attenuation 0.4-0.6, echoes present, no false
    events, 5 recordings per depth band. Weak echoes and no_echo are covered elsewhere.
    """
    rows = []
    for ni, noise in enumerate(NOISE_TYPES):
        for bi, band in enumerate(BAND_ORDER):
            for j in range(5):
                seed = 20_000 + ni * 1000 + bi * 100 + j
                rows.append(_run(tmp_path, noise, 20 + 10 * (j / 4), seed, band))
    df = pd.DataFrame(rows)
    df["ok"] = df["err"] <= TOL
    print("\nGate 2 nominal: fraction within 2 % by noise type")
    print(df.groupby("noise")["ok"].mean().round(2).to_string())
    print("by depth band (report only)")
    print(df.groupby("band")["ok"].mean().reindex(BAND_ORDER).round(2).to_string())
    print(f"mean splash SNR {df.snr_db.mean():.1f} dB, mean first-echo SNR {df.echo1_snr_db.mean():.1f} dB")
    frac = df.groupby("noise")["ok"].mean()
    assert (frac >= PASS_FRAC).all(), frac.to_dict()


def test_snr_breakdown_report(tmp_path):
    """Sweep splash SNR, report where accuracy breaks down (fraction within 2 % < 90 %)."""
    snrs = [30, 25, 20, 15, 10, 5, 0, -5]
    rows = []
    for si, snr in enumerate(snrs):
        for ni, noise in enumerate(NOISE_TYPES):
            for j in range(8):
                rows.append(_run(tmp_path, noise, snr, 40_000 + si * 1000 + ni * 100 + j,
                                 BAND_ORDER[j % 4]))
    df = pd.DataFrame(rows)
    df["ok"] = df["err"] <= TOL
    by_snr = df.groupby("snr_db").agg(frac_ok=("ok", "mean"), echo1_snr_db=("echo1_snr_db", "mean"),
                                      median_err=("err", "median")).sort_index(ascending=False)
    print("\nSNR sweep (splash SNR vs first-echo SNR), all noise types")
    print(by_snr.round(3).to_string())
    print("fraction within 2 % by depth band x SNR")
    print(df.pivot_table(index="band", columns="snr_db", values="ok").reindex(BAND_ORDER).round(2).to_string())
    print("fraction within 2 % by noise type x SNR")
    print(df.pivot_table(index="noise", columns="snr_db", values="ok").round(2).to_string())
    good = [bool(by_snr.loc[s, "frac_ok"] >= PASS_FRAC) for s in by_snr.index]   # descending SNR
    n_pass = next((i for i, g in enumerate(good) if not g), len(good))             # contiguous from the top
    if n_pass == 0:
        print(f"accuracy is below {PASS_FRAC:.0%} at every swept SNR (highest: {by_snr.index[0]} dB)")
    else:
        low = by_snr.index[n_pass - 1]
        print(f"accuracy >= {PASS_FRAC:.0%} down to splash SNR {low} dB "
              f"(first-echo SNR there: {by_snr.loc[low, 'echo1_snr_db']:.1f} dB); "
              + (f"fails at {by_snr.index[n_pass]} dB" if n_pass < len(good) else "no failure in range"))
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "synthetic_roundtrip_snr.csv", index=False)
    assert len(df) == len(snrs) * len(NOISE_TYPES) * 8
