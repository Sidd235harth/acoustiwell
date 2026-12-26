"""Tests for the 20 non-uniform multi-scenario blind recordings in data/disturbed/."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.io import wavfile
from streamlit.testing.v1 import AppTest

from scripts.make_irregular_recordings import IRREGULAR_SCENARIOS, build_irregular_recordings
from test_contract import validate_labels, validate_meta


def test_build_irregular_recordings_are_nonuniform_and_contract_valid(tmp_path: Path):
    rows, summary = build_irregular_recordings(tmp_path, total=10, seed=505, evaluate=True)
    assert len(rows) == 10
    assert summary["median_rms_max_min"] >= 2.0
    assert len({row["peak_level"] for row in rows}) > 3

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


def test_disturbed_recordings_on_disk_and_in_streamlit():
    disturbed_dir = Path(__file__).resolve().parents[1] / "data" / "disturbed"
    wavs = sorted(disturbed_dir.glob("rec_*.wav"))
    assert len(wavs) == 20

    manifest = pd.read_csv(disturbed_dir / "manifest.csv")
    assert len(manifest) == 20
    assert "true_depth_m" not in manifest.columns
    assert manifest["scenario"].value_counts().to_dict() == {s.key: 4 for s in IRREGULAR_SCENARIOS}
    assert float(manifest["rms_max_min"].median()) >= 2.5

    for wav_path in wavs:
        meta = json.loads(wav_path.with_suffix(".json").read_text(encoding="utf-8"))
        labels = json.loads(wav_path.with_suffix(".labels.json").read_text(encoding="utf-8"))
        validate_meta(meta)
        validate_labels(labels)
        assert meta["true_depth_m"] is None

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20).run()
    mode_radio = next(r for r in at.radio if r.label == "Input source")
    mode_radio.set_value("Project data").run()
    assert not at.exception

    choice = next(s for s in at.selectbox if s.key == "project_data_choice")
    assert "disturbed/rec_0001" in choice.options
    assert "disturbed/rec_0020" in choice.options
    choice.set_value("disturbed/rec_0002").run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    depth_val = next(val for label, val in metrics.items() if "Estimated depth" in label)
    assert depth_val == "61.39 m"
