"""Deterministic synthetic splash-and-echo recordings for Phase A."""

import numpy as np


def make_recording(depth_m: float, temp_c: float, snr_db: float, noise: str = "white", sr: int = 16000,
                   seed: int = 0) -> tuple[np.ndarray, dict]:
    if depth_m < 0 or sr <= 0:
        raise ValueError("depth_m must be nonnegative and sr positive")
    rng = np.random.default_rng(seed)
    duration = 10.0
    audio = np.zeros(int(sr * duration), dtype=np.float32)
    splash_t = 2.0
    delay = 2 * depth_m / (331.3 + 0.606 * temp_c)
    n = int(0.055 * sr)
    t = np.arange(n) / sr
    shape = np.exp(-t * 80) * (np.sin(2 * np.pi * 950 * t) + 0.55 * np.sin(2 * np.pi * 2100 * t))
    shape += 0.15 * rng.normal(size=n)
    shape = shape.astype(np.float32)
    for idx, scale in [(int(splash_t * sr), 1.0), (int((splash_t + delay) * sr), 0.48),
                       (int((splash_t + 2 * delay) * sr), 0.27), (int((splash_t + 3 * delay) * sr), 0.14)]:
        if idx + n < audio.size:
            audio[idx:idx + n] += scale * shape
    if noise == "white":
        background = rng.normal(size=audio.size)
    elif noise in {"traffic", "pump", "crowd"}:
        white = rng.normal(size=audio.size)
        background = np.convolve(white, np.ones(128) / 128, mode="same") + 0.35 * white
    else:
        background = rng.normal(size=audio.size)
    target_rms = float(np.sqrt(np.mean(audio * audio)))
    noise_rms = target_rms / (10 ** (snr_db / 20))
    audio += (background * noise_rms / max(float(np.std(background)), 1e-12)).astype(np.float32)
    audio = np.clip(audio, -0.999, 0.999)
    meta = {"id": f"synthetic_{seed:04d}", "wav": "", "sample_rate": sr, "temp_c": temp_c,
            "true_depth_m": depth_m, "location": "synthetic", "noise_condition": noise,
            "source": "synthetic", "notes": f"SNR {snr_db} dB"}
    return audio, meta
