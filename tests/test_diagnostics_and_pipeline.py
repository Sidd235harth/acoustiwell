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


def _app_render_no_echo_case() -> None:
    import app.streamlit_app as app_mod
    from borewell.synthetic import make_recording_full

    audio, meta, _ = make_recording_full(35.0, 25.0, 30.0, "white", sr=16000, seed=99, no_echo=True)
    payload = app_mod._build_analysis_payload(audio, 16000, meta, default_id="no_echo_test")
    app_mod.render_analysis_result(payload)


def test_streamlit_shows_failure_reason_on_no_echo_recording():
    at = AppTest.from_function(_app_render_no_echo_case, default_timeout=15)
    at.run()
    assert not at.exception
    info_texts = [el.value for el in at.info]
    assert any("Why no estimate was produced:" in text for text in info_texts)


def test_short_clip_speech_chatter_with_unperiodic_bursts_rejected():
    sr = 16000
    rng = np.random.default_rng(42)
    audio = (0.002 * rng.standard_normal(4 * sr)).astype(np.float32)
    # 30 syllables/chatter bursts in 4 s (too dense for a single stone drop on a 4 s clip)
    for k in range(30):
        t0 = 0.25 + k * 0.115
        n_w = int(0.035 * sr)
        tt = np.arange(n_w) / sr
        f0 = 140.0 + (k % 4) * 35.0
        syl = (np.sin(2 * np.pi * f0 * tt) * np.sin(np.pi * tt / (n_w / sr))).astype(np.float32)
        i0 = int(t0 * sr)
        audio[i0:i0 + n_w] += 0.12 * syl

    for det in ("threshold", "ml"):
        out = analyze_detailed(audio, sr, {"id": "short_chatter", "temp_c": 27.0}, detector=det)
        assert out["result"]["depth_m"] is None
        assert out["result"]["confidence"] == 0.0
        assert "no_echo" in out["result"]["flags"]


def test_finalize_live_audio_skips_bogus_split_on_non_echo_bursts(monkeypatch, tmp_path: Path):
    import streamlit as st
    import app.streamlit_app as app_mod

    monkeypatch.setattr(app_mod, "RAW_DATA_DIR", tmp_path)
    st.session_state["multi_test_trials"] = []

    sr = 16000
    rng = np.random.default_rng(77)
    audio = np.round(40 * rng.standard_normal(4 * sr)).astype(np.int16)
    # Two separate non-echo noise bursts spaced 2 s apart
    for center in (0.4, 2.6):
        i0 = int(center * sr)
        burst = np.round(3500 * rng.standard_normal(int(0.10 * sr))).astype(np.int16)
        audio[i0:i0 + burst.size] += burst

    payload = app_mod._finalize_live_audio(
        audio,
        live_temp_c=27.2,
        manual_temp_c=None,
        true_depth_input=0.0,
        location="live_test",
        noise_condition="quiet",
        notes="",
        transport="wifi",
        detector="threshold",
        auto_split_drops=True,
        auto_add_multi=True,
    )
    assert payload["result"]["depth_m"] is None
    assert "no_echo" in payload["result"]["flags"]
    assert len(payload["events"]) <= 1
