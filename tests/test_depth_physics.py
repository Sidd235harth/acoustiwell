"""Physics checks plus the no_echo behaviour of the estimator."""
from __future__ import annotations

import numpy as np
import pytest

from helpers import LOW_CONF, PASS_FRAC, analyze_synthetic

depth = pytest.importorskip("borewell.depth")
G = 9.81


def test_speed_of_sound_20c():
    assert depth.speed_of_sound(20) == pytest.approx(343.42, abs=0.05)


@pytest.mark.parametrize("d", [5.0, 32.4, 120.0])
@pytest.mark.parametrize("t", [15.0, 27.5, 35.0])
def test_delay_roundtrip(d, t):
    delay = 2 * d / depth.speed_of_sound(t)
    assert depth.depth_from_delay(delay, t) == pytest.approx(d, rel=1e-9)


def _brute_force_depth(total_s: float, temp_c: float) -> float:
    c = 331.3 + 0.606 * temp_c
    grid = np.linspace(0, 300, 300_001)                      # 1 mm steps
    err = np.abs(np.sqrt(2 * grid / G) + grid / c - total_s)
    return float(grid[np.argmin(err)])


@pytest.mark.parametrize("d", [5.0, 18.7, 55.0, 120.0])
@pytest.mark.parametrize("t", [15.0, 35.0])
def test_freefall_matches_brute_force(d, t):
    c = 331.3 + 0.606 * t
    total = np.sqrt(2 * d / G) + d / c
    assert depth.depth_from_freefall(total, t) == pytest.approx(d, abs=2e-3)
    assert depth.depth_from_freefall(total, t) == pytest.approx(_brute_force_depth(total, t), abs=2e-3)


@pytest.mark.parametrize("det", ["threshold"])
def test_no_echo_gives_none_or_low_confidence(tmp_path, det):
    """Recordings with a splash but no echo: depth None or confidence <= LOW_CONF (>= 90 %)."""
    pytest.importorskip("borewell.pipeline")
    noises = ["white", "pink", "traffic", "pump", "crowd"]
    ok, bad = 0, []
    n = 20
    for i in range(n):
        res, meta, _ = analyze_synthetic(
            tmp_path, depth=[6, 20, 50, 110][i % 4], temp=25, snr=[30, 20, 10, 5][i % 4],
            noise=noises[i % 5], seed=9000 + i, detector=det, no_echo=True,
            false_events=bool(i % 2))
        good = res["depth_m"] is None or res["confidence"] <= LOW_CONF
        ok += good
        if not good:
            bad.append((meta["id"], res["depth_m"], res["confidence"]))
    print(f"no_echo handled: {ok}/{n}; failures: {bad}")
    assert ok / n >= PASS_FRAC, bad
