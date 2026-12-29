from __future__ import annotations

import numpy as np

from borewell.synthetic import make_recording_with_splash


def test_supplied_splash_is_used_for_labelled_echo_recording():
    sample_rate = 16_000
    t = np.arange(int(0.3 * sample_rate)) / sample_rate
    splash = np.sin(2 * np.pi * 900 * t) * np.exp(-t / 0.04)

    audio, meta, labels = make_recording_with_splash(
        50.0, 22.0, 30.0, "white", splash, sample_rate, 91, echo_atten=0.55)

    assert audio.shape == (10 * sample_rate,)
    assert meta["source"] == "synthetic"
    assert "splash_source=user_provided_sample" in meta["notes"]
    assert labels["events"][0]["type"] == "splash"
    assert any(event["type"] == "echo" for event in labels["events"])
