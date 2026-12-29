"""Tests for trained RandomForest ML detector, pipeline integration, and Compare page."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly
from streamlit.testing.v1 import AppTest

from borewell.detect_ml import detect_events
from borewell.pipeline import DEFAULT_MODEL_PATH, analyze, analyze_detailed
from borewell.synthetic import make_recording_full
from scripts.train import _event_f1
from test_contract import validate_result


def test_trained_model_exists_and_detects_contract_events():
    assert DEFAULT_MODEL_PATH.exists(), "Run scripts/train.py to create models/rf_detector.joblib"
    audio, _, _ = make_recording_full(40.0, 25.0, 25.0, "white", sr=16000, seed=77)
    events = detect_events(audio, 16000, str(DEFAULT_MODEL_PATH))

    assert events, "Expected ML detector to find splash/echo events"
    assert events[0].type == "splash"
    assert all(0.0 <= ev.strength <= 1.0 for ev in events)
    assert [ev.t_s for ev in events] == sorted(ev.t_s for ev in events)


def test_ml_detector_handles_silence_and_non_16k_sample_rate():
    silent = np.zeros(16000 * 2, dtype=np.float32)
    assert detect_events(silent, 16000, str(DEFAULT_MODEL_PATH)) == []

    audio_16k, _, _ = make_recording_full(45.0, 25.0, 25.0, "white", sr=16000, seed=88)
    audio_48k = resample_poly(audio_16k, 3, 1).astype(np.float32)
    events = detect_events(audio_48k, 48000, str(DEFAULT_MODEL_PATH))
    assert events and events[0].type == "splash"


@pytest.mark.parametrize("depth_m", [2.0, 5.0, 40.0, 85.0])
def test_pipeline_ml_matches_contract_and_estimates_depth(tmp_path: Path, depth_m: float):
    audio, meta, _ = make_recording_full(depth_m, 25.0, 25.0, "white", sr=16000, seed=int(depth_m * 10) + 300)
    wav_path = tmp_path / "sample.wav"
    meta_path = tmp_path / "sample.json"
    sf.write(wav_path, audio, 16000, subtype="PCM_16")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    res = analyze(wav_path, meta_path, detector="ml")
    validate_result(res)
    assert res["detector"] == "ml"
    assert res["depth_m"] is not None
    assert abs(res["depth_m"] - depth_m) / depth_m <= 0.03


def test_pipeline_ml_rejects_no_echo():
    audio, meta, _ = make_recording_full(40.0, 25.0, 30.0, "white", sr=16000, seed=505, no_echo=True)
    out = analyze_detailed(audio, 16000, meta, detector="ml")
    res = out["result"]
    validate_result(res)
    assert res["depth_m"] is None
    assert res["confidence"] == 0.0
    assert "no_echo" in res["flags"]


def test_event_f1_metric():
    assert _event_f1([1.0, 1.2], [1.01, 1.19]) == pytest.approx(1.0)
    assert _event_f1([], [1.0]) == 0.0
    assert _event_f1([], []) == 1.0


def test_streamlit_ml_detector_and_compare_page():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    det_radio = next(r for r in at.radio if r.key == "analyze_detector_choice")
    assert "ml" in det_radio.options
    det_radio.set_value("ml").run()
    assert not at.exception

    src_radio = next(r for r in at.radio if r.key == "analyze_source_mode")
    src_radio.set_value("Project data").run()
    assert not at.exception

    nav_radio = next(r for r in at.radio if r.label == "Workspace")
    nav_radio.set_value("Compare").run()
    assert not at.exception
    assert not at.info  # Compare page loads results/compare.csv instead of empty-state info
