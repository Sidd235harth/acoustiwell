"""Tests for end-to-end diagnostics, timing validity, and waveform event parity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from borewell.depth import speed_of_sound
from borewell.pipeline import analyze_detailed
from borewell.synthetic import make_recording_full


@pytest.mark.parametrize("depth_m,temp_c", [(15.0, 20.0), (40.0, 25.0), (90.0, 35.0)])
def test_known_echo_delay_depth_formula_and_used_events(depth_m: float, temp_c: float):
    sr = 16000
    audio, meta, _ = make_recording_full(depth_m, temp_c, snr_db=25.0, noise="white", sr=sr, seed=123)
    out = analyze_detailed(audio, sr, meta)
    res = out["result"]
    diag = out["diagnostics"]
    used = out["events"]

    assert res["depth_m"] is not None
    assert abs(res["depth_m"] - depth_m) / depth_m <= 0.02
    expected_c = speed_of_sound(temp_c)
    assert res["c_mps"] == pytest.approx(expected_c)
    assert res["depth_m"] == pytest.approx(expected_c * res["delay_s"] / 2.0)

    # Waveform events used must contain exactly 1 splash + echo_count echoes
    assert used[0]["type"] == "splash"
    assert sum(1 for e in used if e["type"] == "echo") == res["echo_count"]
    assert diag["status"] == "ok"
    assert diag["failure_reason"] is None
    assert diag["depth_inputs"]["estimated_depth_m"] == pytest.approx(res["depth_m"], abs=1e-3)


def test_splash_with_no_echo_reports_reason_and_zero_confidence():
    sr = 16000
    audio, meta, _ = make_recording_full(35.0, 25.0, snr_db=30.0, noise="white", sr=sr, seed=55, no_echo=True)
    out = analyze_detailed(audio, sr, meta)
    res = out["result"]
    diag = out["diagnostics"]

    assert res["depth_m"] is None
    assert res["delay_s"] is None
    assert res["echo_count"] == 0
    assert res["confidence"] == 0.0
    assert "no_echo" in res["flags"]
    assert [e["type"] for e in out["events"]] == ["splash"]
    assert diag["status"] == "no_estimate"
    assert diag["failure_reason"]
    assert diag["signal_and_thresholds"]["adaptive_threshold"] > 0


def test_out_of_range_echo_is_rejected_and_not_shown_as_used():
    sr = 16000
    n = 10 * sr
    rng = np.random.default_rng(19)
    audio = (0.002 * rng.standard_normal(n)).astype(np.float32)
    t = np.arange(int(0.025 * sr)) / sr
    pulse = np.sin(2 * np.pi * 1200 * t) * np.exp(-t / 0.006)
    # Splash at 1.5 s, copy at 3.5 s (delay 2.0 s -> ~346 m > 120 m max)
    audio[int(1.5 * sr):int(1.5 * sr) + pulse.size] += (0.8 * pulse).astype(np.float32)
    audio[int(3.5 * sr):int(3.5 * sr) + pulse.size] += (0.4 * pulse).astype(np.float32)

    out = analyze_detailed(audio, sr, {"id": "too_deep", "temp_c": 25.0})
    res = out["result"]
    diag = out["diagnostics"]

    assert res["depth_m"] is None
    assert res["delay_s"] is None
    assert res["echo_count"] == 0
    assert res["confidence"] == 0.0
    assert "out_of_range" in res["flags"]
    assert [e["type"] for e in out["events"]] == ["splash"]
    assert "maximum supported depth" in (diag["failure_reason"] or "")
    rejected_cands = [c for c in diag["candidates"] if c["role"] == "echo_candidate"]
    assert rejected_cands and rejected_cands[0]["status"] == "rejected"
    assert rejected_cands[0]["rejection_reasons"]


def test_pre_splash_bump_diagnostics_mark_rejected():
    sr = 16000
    audio, meta, _ = make_recording_full(40.0, 25.0, snr_db=25.0, noise="white", sr=sr, seed=7)
    t = np.arange(int(0.03 * sr)) / sr
    bump = (0.2 * np.sin(2 * np.pi * 800 * t) * np.exp(-t / 0.008)).astype(np.float32)
    audio[int(0.25 * sr):int(0.25 * sr) + bump.size] += bump

    out = analyze_detailed(audio, sr, meta)
    cands = out["diagnostics"]["candidates"]
    pre = [c for c in cands if c["role"] == "pre_splash"]
    assert pre and pre[0]["status"] == "rejected"
    assert "before_strongest_splash" in pre[0]["rejection_reasons"]
    assert out["result"]["depth_m"] is not None


def test_streamlit_shows_failure_reason_on_no_echo_recording(monkeypatch, tmp_path: Path):
    import app.streamlit_app as app_mod

    sr = 16000
    audio, meta, _ = make_recording_full(35.0, 25.0, snr_db=30.0, noise="white", sr=sr, seed=99, no_echo=True)
    import soundfile as sf
    import json

    wav_path = tmp_path / "rec_0001.wav"
    meta_path = tmp_path / "rec_0001.json"
    sf.write(wav_path, audio, sr, subtype="PCM_16")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.setattr(
        app_mod,
        "list_project_recordings",
        lambda: [("raw/rec_0001", wav_path, meta_path)],
    )
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    mode = next(r for r in at.radio if r.label == "Input source")
    mode.set_value("Project data").run()
    assert not at.exception
    info_texts = [el.value for el in at.info]
    assert any("Why no estimate was produced:" in text for text in info_texts)
