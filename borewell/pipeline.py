"""End-to-end analysis and command-line interface."""

import argparse
import json
from pathlib import Path

import numpy as np

from .confidence import score
from .depth import depth_from_delay, speed_of_sound
from .detect_threshold import detect_events as threshold_detect
from .echo import ECHO_CONFIG, MAX_DEPTH_M, estimate_delay_with_status, validate_echo_events
from .io import load_meta, load_wav


def analyze(wav_path, meta_path, detector="threshold") -> dict:
    audio, sr = load_wav(wav_path)
    meta = load_meta(meta_path)
    if detector != "threshold":
        raise NotImplementedError("Phase A supports the threshold detector; ML integration is pending")
    events = threshold_detect(audio, sr)
    raw_temp_c = meta.get("temp_c")
    no_temp = raw_temp_c is None
    temp_c = 20.0 if no_temp else float(raw_temp_c)
    splashes = [event for event in events if event.type == "splash"]
    validated, excessive = validate_echo_events(audio, sr, events, temp_c)
    events = splashes[:1] + validated
    delay, echo_count, quality, coarse_timing, periodic_quality = estimate_delay_with_status(
        audio, sr, events, temp_c)
    flags = []
    if no_temp:
        flags.append("no_temp")
    if excessive:
        flags.append("low_snr")
    if echo_count == 0:
        flags.append("no_echo")
        depth = None
    else:
        estimated_depth = depth_from_delay(delay, temp_c)
        depth = estimated_depth if estimated_depth <= MAX_DEPTH_M else None
        if depth is None:
            flags.append("out_of_range")
        if echo_count == 1:
            flags.append("single_echo")
    if coarse_timing:
        flags.append("coarse_timing")
    noise = audio - np.convolve(audio, np.ones(max(3, int(0.01 * sr))) / max(3, int(0.01 * sr)), mode="same")
    signal_rms = float(np.sqrt(np.mean(audio * audio)))
    noise_rms = float(np.sqrt(np.mean(noise * noise)))
    snr_db = 20 * np.log10(max(signal_rms, 1e-12) / max(noise_rms, 1e-12))
    confidence = score(quality, echo_count, snr_db, 0.0, 1.0 if events else 0.0)
    if excessive:
        confidence = min(confidence, 0.30)
    if echo_count == 1:
        confidence = min(confidence, 0.50)
    if coarse_timing:
        confidence *= 0.7
    if echo_count and periodic_quality < ECHO_CONFIG.periodic_noise_margin:
        confidence = min(confidence, 0.30)
        flags.append("low_snr")
    if no_temp:
        confidence = min(confidence, 0.50)
    flags = list(dict.fromkeys(flags))
    return {"id": meta.get("id", Path(wav_path).stem), "detector": detector, "depth_m": depth,
            "delay_s": delay if echo_count else None, "c_mps": speed_of_sound(temp_c),
            "confidence": confidence, "echo_count": echo_count, "method": "echo",
            "freefall_depth_m": None, "flags": flags,
            "events": [{"type": e.type, "t_s": e.t_s, "strength": e.strength} for e in events]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate borewell depth from a WAV recording")
    parser.add_argument("wav")
    parser.add_argument("meta_json")
    parser.add_argument("--detector", default="threshold", choices=("threshold", "ml"))
    args = parser.parse_args()
    print(json.dumps(analyze(args.wav, args.meta_json, args.detector), indent=2))


if __name__ == "__main__":
    main()
