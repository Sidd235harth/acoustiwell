"""Tests for generated splash + multi-echo demo recordings and UI listing."""
from __future__ import annotations

import json
from pathlib import Path

from scipy.io import wavfile
from streamlit.testing.v1 import AppTest

from borewell.pipeline import analyze
from scripts.make_demo_recordings import DEFAULT_DEMO_SPECS, build_demo_recordings
from test_contract import validate_labels, validate_meta


def test_build_demo_recordings_matches_contract_and_estimates_depth(tmp_path: Path):
    rows = build_demo_recordings(tmp_path, DEFAULT_DEMO_SPECS[:3])
    assert len(rows) == 3

    for spec, row in zip(DEFAULT_DEMO_SPECS[:3], rows):
        wav_path = tmp_path / f"{spec.rec_id}.wav"
        meta_path = tmp_path / f"{spec.rec_id}.json"
        labels_path = tmp_path / f"{spec.rec_id}.labels.json"
        assert wav_path.exists() and meta_path.exists() and labels_path.exists()

        sr, pcm = wavfile.read(wav_path)
        assert sr == 16000 and pcm.ndim == 1 and len(pcm) == 160000
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        validate_meta(meta)
        validate_labels(labels)
        assert meta["source"] == "synthetic"
        assert meta["true_depth_m"] is None

        for det in ("threshold", "ml"):
            res = analyze(wav_path, meta_path, detector=det)
            assert res["depth_m"] is not None
            assert res["echo_count"] >= 2
            assert abs(res["depth_m"] - spec.depth_m) / spec.depth_m <= 0.01

        assert row["label_echo_count"] >= 2


def test_demo_recordings_on_disk_and_in_streamlit():
    demo_dir = Path(__file__).resolve().parents[1] / "data" / "demo"
    wavs = sorted(demo_dir.glob("rec_*.wav"))
    assert len(wavs) == len(DEFAULT_DEMO_SPECS)

    for wav_path, spec in zip(wavs, DEFAULT_DEMO_SPECS):
        meta_path = wav_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        validate_meta(meta)
        assert meta["true_depth_m"] is None
        res = analyze(wav_path, meta_path, detector="threshold")
        assert res["depth_m"] is not None
        assert res["echo_count"] >= 2
        assert abs(res["depth_m"] - spec.depth_m) / spec.depth_m <= 0.01

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20).run()
    mode_radio = next(r for r in at.radio if r.label == "Input source")
    mode_radio.set_value("Project data").run()
    assert not at.exception
    choice = next(s for s in at.selectbox if s.key == "project_data_choice")
    assert choice.value == "demo/rec_0001"
    metrics = {m.label: m.value for m in at.metric}
    depth_val = next(val for label, val in metrics.items() if "Estimated depth" in label)
    echoes_val = next(val for label, val in metrics.items() if "Echoes found" in label)
    assert depth_val == "25.00 m"
    assert echoes_val == "3"
