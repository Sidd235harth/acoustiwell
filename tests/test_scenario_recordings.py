"""Tests for the 100 multi-scenario blind splash + echo recordings."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.io import wavfile
from streamlit.testing.v1 import AppTest

from scripts.make_scenario_recordings import SCENARIOS, build_scenario_recordings
from test_contract import validate_labels, validate_meta


def test_build_scenario_recordings_small_batch(tmp_path: Path):
    rows, summary = build_scenario_recordings(tmp_path, total=10, seed=77, evaluate=True)
    assert len(rows) == 10
    assert summary["total"] == 10
    assert set(summary["by_scenario"]) == {s.key for s in SCENARIOS}
    assert all(count == 2 for count in summary["by_scenario"].values())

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


def test_scenario_recordings_on_disk_and_in_streamlit():
    scenario_dir = Path(__file__).resolve().parents[1] / "data" / "scenarios"
    wavs = sorted(scenario_dir.glob("rec_*.wav"))
    assert len(wavs) == 100

    manifest = pd.read_csv(scenario_dir / "manifest.csv")
    assert len(manifest) == 100
    assert "true_depth_m" not in manifest.columns
    assert manifest["scenario"].value_counts().to_dict() == {s.key: 20 for s in SCENARIOS}

    # Verify a sample across all 5 scenarios is contract-compliant & blind
    for wav_path in wavs[:10]:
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
    assert "scenarios/rec_0001" in choice.options
    assert "scenarios/rec_0100" in choice.options
    choice.set_value("scenarios/rec_0004").run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    depth_val = next(val for label, val in metrics.items() if "Estimated depth" in label)
    assert depth_val != "No estimate"
