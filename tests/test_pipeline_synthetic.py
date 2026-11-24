import json

import numpy as np
import soundfile as sf

from borewell.pipeline import analyze
from borewell.synthetic import make_recording


def test_synthetic_round_trip_within_two_percent(tmp_path):
    audio, meta = make_recording(30, 20, 25, seed=2)
    wav = tmp_path / "sample.wav"
    metadata = tmp_path / "sample.json"
    sf.write(wav, audio, meta["sample_rate"])
    metadata.write_text(json.dumps(meta), encoding="utf-8")
    result = analyze(wav, metadata)
    assert result["depth_m"] is not None
    assert abs(result["depth_m"] - 30) / 30 <= 0.02


def test_no_echo_returns_flag_and_no_depth(tmp_path):
    audio = np.zeros(16000 * 10, dtype=np.float32)
    wav = tmp_path / "silent.wav"
    metadata = tmp_path / "silent.json"
    sf.write(wav, audio, 16000)
    metadata.write_text(json.dumps({"id": "silent", "temp_c": 20}), encoding="utf-8")
    result = analyze(wav, metadata)
    assert "no_echo" in result["flags"]
    assert result["depth_m"] is None
