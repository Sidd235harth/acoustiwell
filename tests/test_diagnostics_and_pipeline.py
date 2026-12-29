"""Tests for end-to-end diagnostics, timing validity, and waveform event parity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from borewell.depth import depth_from_delay, speed_of_sound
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


def test_echo_solver_has_no_configured_maximum_depth():
    sr = 16000
    n = 10 * sr
    rng = np.random.default_rng(19)
    audio = (0.002 * rng.standard_normal(n)).astype(np.float32)
    t = np.arange(int(0.025 * sr)) / sr
    pulse = np.sin(2 * np.pi * 1200 * t) * np.exp(-t / 0.006)
    # Splash at 1.5 s, then a three-echo train at 2.0 s intervals (~346 m).
    audio[int(1.5 * sr):int(1.5 * sr) + pulse.size] += (0.8 * pulse).astype(np.float32)
    for at, gain in ((3.5, 0.4), (5.5, 0.2), (7.5, 0.1)):
        audio[int(at * sr):int(at * sr) + pulse.size] += (gain * pulse).astype(np.float32)

    out = analyze_detailed(audio, sr, {"id": "too_deep", "temp_c": 25.0})
    res = out["result"]
    diag = out["diagnostics"]

    assert "out_of_range" not in res["flags"]
    assert diag["depth_inputs"]["max_depth_m"] is None
    assert depth_from_delay(2.0, 25.0) == pytest.approx(346.45)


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


@pytest.mark.parametrize("depth_m", [0.50, 2.0, 5.0])
def test_shallow_echo_depths_are_recovered(depth_m: float):
    sr = 16000
    audio, meta, _ = make_recording_full(depth_m, 25.0, 25.0, "white", sr=sr, seed=int(depth_m * 100) + 11)
    out = analyze_detailed(audio, sr, meta, detector="threshold")
    res = out["result"]
    assert res["depth_m"] is not None
    assert abs(res["depth_m"] - depth_m) / depth_m <= 0.05


def test_armed_freefall_ignores_pre_release_chatter_and_solves_175ms_plus():
    sr = 16000
    rng = np.random.default_rng(321)
    audio = (0.001 * rng.standard_normal(4 * sr)).astype(np.float32)
    # Loud pre-release room chatter at 0.50 s must be ignored once armed at release=1.50 s.
    t_chat = np.arange(int(0.05 * sr)) / sr
    chatter = (0.9 * np.sin(2 * np.pi * 650 * t_chat) * np.exp(-t_chat / 0.015)).astype(np.float32)
    audio[int(0.50 * sr):int(0.50 * sr) + chatter.size] += chatter

    # Real splash at 1.50 + 0.1753 s -> 0.15 m (~15.0 cm) at 20 C
    release_t = 1.50
    splash_t = release_t + 0.1753
    t_sp = np.arange(int(0.04 * sr)) / sr
    splash = (0.35 * np.sin(2 * np.pi * 1100 * t_sp) * np.exp(-t_sp / 0.01)).astype(np.float32)
    i_sp = int(round(splash_t * sr))
    audio[i_sp:i_sp + splash.size] += splash

    out = analyze_detailed(
        audio,
        sr,
        {"id": "bucket_15cm", "temp_c": 20.0, "drop_release_t_s": release_t},
        detector="threshold",
    )
    res = out["result"]
    assert res["method"] == "freefall"
    assert res["depth_m"] == pytest.approx(0.15, abs=0.02)
    assert "freefall_only" in res["flags"]
    assert out["diagnostics"]["depth_inputs"]["freefall_time_s"] >= 0.170
    pre_arm = [c for c in out["diagnostics"]["candidates"] if c["role"] == "pre_arm"]
    assert pre_arm and pre_arm[0]["status"] == "rejected"


def test_app_format_depth_switches_cm_below_1m_and_meters_above():
    import app.streamlit_app as app_mod

    assert app_mod.format_depth_m(None) == "No estimate"
    assert app_mod.format_depth_m(0.15) == "15.0 cm"
    assert app_mod.format_depth_m(0.845) == "84.5 cm"
    assert app_mod.format_depth_m(1.0) == "1.00 m"
    assert app_mod.format_depth_m(12.345) == "12.35 m"


def test_acoustic_tap_start_resolves_both_soft_and_loud_taps_and_ignores_early_clicks():
    from borewell.pipeline import analyze_detailed

    sr = 16000
    rng = np.random.default_rng(71)
    audio = (0.002 * rng.standard_normal(int(3.0 * sr))).astype(np.float32)

    # Mouse-click noise right at arm start (0.15 s) must be ignored by 0.45 s guard.
    t_click = np.arange(int(0.015 * sr)) / sr
    click = (0.20 * np.sin(2 * np.pi * 2200 * t_click) * np.exp(-t_click / 0.003)).astype(np.float32)
    audio[int(0.15 * sr):int(0.15 * sr) + click.size] += click

    # Soft rim-tap at 1.00 s + louder splash at 1.246 s (~29.5 cm)
    t_tap = np.arange(int(0.02 * sr)) / sr
    tap = (0.16 * np.sin(2 * np.pi * 1800 * t_tap) * np.exp(-t_tap / 0.004)).astype(np.float32)
    audio[int(1.00 * sr):int(1.00 * sr) + tap.size] += tap

    t_sp = np.arange(int(0.06 * sr)) / sr
    splash = (0.65 * np.sin(2 * np.pi * 650 * t_sp) * np.exp(-t_sp / 0.018)).astype(np.float32)
    audio[int(1.246 * sr):int(1.246 * sr) + splash.size] += splash

    out_soft = analyze_detailed(
        audio, sr, {"id": "tap_soft", "temp_c": 25.0, "release_mode": "acoustic_tap"}
    )
    assert out_soft["result"]["method"] == "freefall"
    assert out_soft["result"]["depth_m"] == pytest.approx(0.295, abs=0.02)

    # Also verify loud rim-tap (0.85) + quieter splash (0.35) separated by quiet freefall
    audio2 = (0.002 * rng.standard_normal(int(3.0 * sr))).astype(np.float32)
    tap_loud = (0.85 * np.sin(2 * np.pi * 1800 * t_tap) * np.exp(-t_tap / 0.004)).astype(np.float32)
    splash_soft = (0.35 * np.sin(2 * np.pi * 650 * t_sp) * np.exp(-t_sp / 0.018)).astype(np.float32)
    audio2[int(0.90 * sr):int(0.90 * sr) + tap_loud.size] += tap_loud
    audio2[int(1.12 * sr):int(1.12 * sr) + splash_soft.size] += splash_soft

    out_loud = analyze_detailed(
        audio2, sr, {"id": "tap_loud", "temp_c": 25.0, "release_mode": "acoustic_tap"}
    )
    assert out_loud["result"]["method"] == "freefall"
    assert out_loud["result"]["depth_m"] == pytest.approx(0.235, abs=0.025)
