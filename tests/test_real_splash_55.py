"""Tests for the 55 single-splash + multi-echo clips in data/real_splash_55/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.io import wavfile
from streamlit.testing.v1 import AppTest

from borewell.pipeline import analyze
from scripts.make_irregular_recordings import IRREGULAR_SCENARIOS
from scripts.make_real_splash_55 import build_real_splash_55_recordings
from test_contract import validate_labels, validate_meta


def test_build_real_splash_55_subset_matches_contract(tmp_path: Path):
    rows, summary = build_real_splash_55_recordings(out_dir=tmp_path, total=5, seed=303)
    assert len(rows) == 5
    assert summary["stems_used"] == 4
    assert summary["threshold_within_2pct"] == 5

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

        types = [ev["type"] for ev in labels["events"]]
        assert types[0] == "splash"
        assert types.count("splash") == 1
        assert 2 <= types.count("echo") <= 4

        res = analyze(wav_path, meta_path, detector="threshold")
        assert res["depth_m"] is not None
        assert res["echo_count"] >= 2


def test_real_splash_55_on_disk_and_in_streamlit():
    target_dir = Path(__file__).resolve().parents[1] / "data" / "real_splash_55"
    wavs = sorted(target_dir.glob("rec_*.wav"))
    assert len(wavs) == 55

    manifest = pd.read_csv(target_dir / "manifest.csv")
    assert len(manifest) == 55
    assert "true_depth_m" not in manifest.columns
    assert manifest["scenario"].value_counts().to_dict() == {s.key: 11 for s in IRREGULAR_SCENARIOS}
    assert float(manifest["rms_max_min"].median()) >= 2.0

    high_conf = 0
    for wav_path in wavs:
        meta_path = wav_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = json.loads(wav_path.with_suffix(".labels.json").read_text(encoding="utf-8"))
        validate_meta(meta)
        validate_labels(labels)
        assert meta["source"] == "synthetic"
        assert meta["true_depth_m"] is None

        types = [ev["type"] for ev in labels["events"]]
        assert types.count("splash") == 1
        assert 2 <= types.count("echo") <= 4

        res = analyze(wav_path, meta_path, detector="threshold")
        assert res["depth_m"] is not None
        assert res["echo_count"] >= 2
        if res["confidence"] >= 0.70:
            high_conf += 1
    assert high_conf >= 50

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25).run()
    mode_radio = next(r for r in at.radio if r.label == "Input source")
    mode_radio.set_value("Project data").run()
    assert not at.exception

    choice = next(s for s in at.selectbox if s.key == "project_data_choice")
    assert "real_splash_55/rec_0001" in choice.options
    assert "real_splash_55/rec_0055" in choice.options
    choice.set_value("real_splash_55/rec_0001").run()
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    depth_val = next(val for label, val in metrics.items() if "Estimated depth" in label)
    echoes_val = next(val for label, val in metrics.items() if "Echoes found" in label)
    assert depth_val != "No estimate"
    assert int(echoes_val) >= 2
