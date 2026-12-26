"""Tests for non-silent, varied-waveform, high-confidence clips in data/field_rich/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.io import wavfile
from streamlit.testing.v1 import AppTest

from borewell.pipeline import analyze
from scripts.make_field_rich_recordings import build_field_rich_recordings
from scripts.make_irregular_recordings import IRREGULAR_SCENARIOS
from test_contract import validate_labels, validate_meta


def test_build_field_rich_recordings_active_varied_and_high_conf(tmp_path: Path):
    rows, summary = build_field_rich_recordings(tmp_path, total=5, seed=707, evaluate=True)
    assert len(rows) == 5
    assert summary["min_1s_rms_floor"] >= 0.015
    assert summary["median_rms_max_min"] >= 2.0
    assert summary["threshold_high_conf"] >= 4

    for row in rows:
        rid = row["id"]
        wav_path = tmp_path / f"{rid}.wav"
        meta_path = tmp_path / f"{rid}.json"
        labels_path = tmp_path / f"{rid}.labels.json"
        assert wav_path.exists() and meta_path.exists() and labels_path.exists()

        sr, pcm = wavfile.read(wav_path)
        assert sr == 16000 and pcm.ndim == 1 and len(pcm) == 160000
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        validate_meta(meta)
        validate_labels(labels)
        assert meta["source"] == "synthetic"
        assert meta["true_depth_m"] is None


def test_field_rich_recordings_on_disk_and_in_streamlit():
    target_dir = Path(__file__).resolve().parents[1] / "data" / "field_rich"
    wavs = sorted(target_dir.glob("rec_*.wav"))
    assert len(wavs) == 20

    manifest = pd.read_csv(target_dir / "manifest.csv")
    assert len(manifest) == 20
    assert "true_depth_m" not in manifest.columns
    assert manifest["scenario"].value_counts().to_dict() == {s.key: 4 for s in IRREGULAR_SCENARIOS}
    assert float(manifest["min_1s_rms"].min()) >= 0.015
    assert float(manifest["rms_max_min"].median()) >= 2.0

    high_conf_count = 0
    for wav_path in wavs:
        meta_path = wav_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = json.loads(wav_path.with_suffix(".labels.json").read_text(encoding="utf-8"))
        validate_meta(meta)
        validate_labels(labels)
        assert meta["true_depth_m"] is None
        res = analyze(wav_path, meta_path, detector="threshold")
        assert res["depth_m"] is not None
        if res["confidence"] >= 0.70 and res["echo_count"] >= 2:
            high_conf_count += 1
    assert high_conf_count >= 18

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20).run()
    mode_radio = next(r for r in at.radio if r.label == "Input source")
    mode_radio.set_value("Project data").run()
    assert not at.exception

    choice = next(s for s in at.selectbox if s.key == "project_data_choice")
    assert "field_rich/rec_0001" in choice.options
    assert "field_rich/rec_0020" in choice.options
    choice.set_value("field_rich/rec_0001").run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    depth_val = next(val for label, val in metrics.items() if "Estimated depth" in label)
    conf_val = next(val for label, val in metrics.items() if "Confidence" in label)
    assert depth_val != "No estimate"
    assert int(conf_val.rstrip("%")) >= 70
