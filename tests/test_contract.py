"""Contract v1 shapes: metadata, labels, event lists, results (plus the synthetic dataset on disk)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from borewell.synthetic import NOISE_TYPES, make_recording_full, save_recording

META_KEYS = {"id", "wav", "sample_rate", "temp_c", "true_depth_m", "location",
             "noise_condition", "source", "notes"}
NOISE_CONDITIONS = {"quiet", "traffic", "pump", "crowd", "other"}
RESULT_KEYS = {"id", "detector", "depth_m", "delay_s", "c_mps", "confidence", "echo_count",
               "method", "freefall_depth_m", "flags"}
num = (int, float)


def validate_meta(m: dict) -> None:
    assert set(m) == META_KEYS, set(m) ^ META_KEYS
    assert isinstance(m["id"], str) and m["wav"] == f"{m['id']}.wav"
    assert m["sample_rate"] == 16000 and isinstance(m["temp_c"], num)
    assert m["true_depth_m"] is None or m["true_depth_m"] > 0
    assert m["noise_condition"] in NOISE_CONDITIONS and m["source"] in {"real", "synthetic"}
    assert isinstance(m["location"], str) and isinstance(m["notes"], str)


def validate_labels(lab: dict, duration_s: float = 10.0) -> None:
    """Contract: {"events": [{type, t_s}]}. Optional extra: echo_snr_db on echoes (flagged in checkpoint)."""
    assert set(lab) == {"events"}
    ev = lab["events"]
    assert all(e["type"] in {"splash", "echo"} and isinstance(e["t_s"], num) for e in ev)
    assert all(0 <= e["t_s"] < duration_s for e in ev)
    assert all(set(e) <= {"type", "t_s", "echo_snr_db"} for e in ev)
    assert all(("echo_snr_db" in e) == (e["type"] == "echo") for e in ev)
    t = [e["t_s"] for e in ev]
    assert t == sorted(t), "events must be in time order"
    if ev:
        assert ev[0]["type"] == "splash" and sum(e["type"] == "splash" for e in ev) == 1


def validate_event_list(el: dict) -> None:
    assert set(el) == {"id", "detector", "events"} and el["detector"] in {"threshold", "ml"}
    for e in el["events"]:
        assert set(e) == {"type", "t_s", "strength"} and e["type"] in {"splash", "echo"}
        assert isinstance(e["t_s"], num) and 0 <= e["strength"] <= 1


def validate_result(r: dict) -> None:
    assert set(r) == RESULT_KEYS, set(r) ^ RESULT_KEYS
    assert r["detector"] in {"threshold", "ml"} and r["method"] in {"echo", "freefall", "fused"}
    assert r["depth_m"] is None or r["depth_m"] > 0
    assert 0 <= r["confidence"] <= 1 and isinstance(r["echo_count"], int)
    assert isinstance(r["flags"], list) and all(isinstance(f, str) for f in r["flags"])


@pytest.mark.parametrize("noise", NOISE_TYPES)
def test_generator_output_matches_contract(tmp_path, noise):
    audio, meta, labels = make_recording_full(30, 25, 10, noise, seed=5, false_events=True)
    assert audio.dtype == np.float32 and audio.shape == (160000,) and np.abs(audio).max() <= 1
    validate_meta(meta)
    validate_labels(labels)
    save_recording(tmp_path, "rec_0001", audio, meta, labels)
    sr, pcm = wavfile.read(tmp_path / "rec_0001.wav")
    assert sr == 16000 and pcm.dtype == np.int16 and pcm.ndim == 1 and len(pcm) == 160000
    validate_meta(json.loads((tmp_path / "rec_0001.json").read_text()))
    validate_labels(json.loads((tmp_path / "rec_0001.labels.json").read_text()))


def test_no_echo_labels_only_splash():
    _, _, labels = make_recording_full(30, 25, 30, "white", seed=1, no_echo=True, false_events=True)
    assert [e["type"] for e in labels["events"]] == ["splash"]


def test_contract_examples():
    validate_event_list({"id": "rec_0001", "detector": "threshold", "events": [
        {"type": "splash", "t_s": 2.413, "strength": 0.92}, {"type": "echo", "t_s": 2.607, "strength": 0.41}]})
    validate_result({"id": "rec_0001", "detector": "threshold", "depth_m": 33.1, "delay_s": 0.193,
                     "c_mps": 346.6, "confidence": 0.82, "echo_count": 3, "method": "echo",
                     "freefall_depth_m": None, "flags": []})


def test_pipeline_result_matches_contract(tmp_path):
    pytest.importorskip("borewell.pipeline")
    from helpers import analyze_synthetic
    for i, d in enumerate((7, 40, 110)):
        res, _, _ = analyze_synthetic(tmp_path, d, 25, 25, "white", 100 + i)
        validate_result(res)


def test_dataset_on_disk_matches_contract():
    root = Path(__file__).resolve().parents[1] / "data" / "synthetic"
    metas = sorted(root.glob("rec_*.json")) if root.exists() else []
    metas = [p for p in metas if not p.name.endswith(".labels.json")]
    if not metas:
        pytest.skip("run scripts/make_dataset.py first")
    for p in metas:
        validate_meta(json.loads(p.read_text()))
        validate_labels(json.loads(p.with_suffix("").with_suffix(".labels.json").read_text()))
        assert p.with_suffix(".wav").exists()
