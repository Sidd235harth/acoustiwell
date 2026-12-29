"""Synthetic borewell recordings with ground-truth labels (contract v1).

See docs/synthetic_notes.md for what this model assumes and what it ignores.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

NOISE_TYPES = ("white", "pink", "traffic", "pump", "crowd")
NOISE_CONDITION = {"white": "quiet", "pink": "quiet", "traffic": "traffic",
                   "pump": "pump", "crowd": "crowd"}
DURATION_S = 10.0
SYNTH_MIN_AMP = 0.01   # one threshold: echoes below this (relative to splash) are neither
                       # synthesised nor labelled; every labelled echo is really in the audio
SNR_WINDOW_S = 0.3     # SNR reference: clean power averaged over a 0.3 s window
AMBIGUOUS_ECHO_SNR_DB = 0.0   # labelled echoes below this echo SNR: training should ignore (-1)
DEPTH_BANDS = ((0, 10, "shallow"), (10, 35, "overlap"), (35, 100, "mid"), (100, 1e9, "deep"))


def depth_band(depth_m: float) -> str:
    """shallow <10 m (echo gap <60 ms); overlap 10-35 m (echoes ride on the splash tail);
    mid 35-100 m; deep >=100 m. Stratify every accuracy result by this."""
    return next(name for lo, hi, name in DEPTH_BANDS if lo <= depth_m < hi)


def _c(temp_c: float) -> float:
    return 331.3 + 0.606 * temp_c


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.std(x) + 1e-12)


def _filt(x: np.ndarray, sr: int, btype: str, fc, order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth filter (no group delay, so labels stay exact)."""
    fc = np.minimum(fc, 0.45 * sr)
    sos = signal.butter(order, fc, btype=btype, fs=sr, output="sos")
    return signal.sosfiltfilt(sos, x)


def _splash(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Short decaying noise burst + damped low-frequency oscillation, peak 1."""
    n = int(0.3 * sr)
    t = np.arange(n) / sr
    burst = rng.standard_normal(n) * np.exp(-t / rng.uniform(0.015, 0.04))
    burst = _filt(burst, sr, "band", [300, 6000])
    burst /= np.max(np.abs(burst))
    f0 = rng.uniform(300, 3000)
    osc = 0.6 * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi)) \
        * np.exp(-t / rng.uniform(0.03, 0.08))
    w = (burst + osc) * np.minimum(1.0, t / 0.001)  # 1 ms attack
    return w / np.max(np.abs(w))


def _place(buf: np.ndarray, wave: np.ndarray, t_s: float, sr: int, gain: float) -> None:
    """Add `wave` into `buf` at fractional-sample time t_s (cubic-spline shift)."""
    pos = t_s * sr
    i0 = int(np.floor(pos))
    shifted = ndimage.shift(np.concatenate([wave, np.zeros(4)]), pos - i0,
                            order=3, mode="constant")
    end = min(len(buf), i0 + len(shifted))
    if end > i0 >= 0:
        buf[i0:end] += gain * shifted[: end - i0]


def _tail(sr: int, rng: np.random.Generator) -> np.ndarray:
    """Small random reverb tail (20-80 ms), low-passed noise with exponential decay."""
    dur = rng.uniform(0.02, 0.08)
    n = int(dur * sr)
    t = np.arange(n) / sr
    x = _filt(rng.standard_normal(n) * np.exp(-t / (dur / 4)), sr, "low", 2000)
    return 0.2 * x / (np.max(np.abs(x)) + 1e-12)


def _echo_wave(splash: np.ndarray, sr: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-th echo: low-passed splash (more each bounce) plus a reverb tail."""
    fc = max(600.0, rng.uniform(2500, 4500) * 0.75 ** (k - 1))
    w = _filt(splash, sr, "low", fc)
    tail = _tail(sr, rng)
    out = np.zeros(max(len(w), len(tail)))
    out[: len(w)] += w
    out[: len(tail)] += tail
    return out


def _noise(kind: str, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Unit-variance noise of the requested type."""
    t = np.arange(n) / sr
    if kind == "white":
        x = rng.standard_normal(n)
    elif kind == "pink":
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1 / sr)
        f[0] = f[1]
        x = np.fft.irfft(spec / np.sqrt(f), n)
    elif kind == "traffic":
        x = _filt(rng.standard_normal(n), sr, "low", 200, 4)
        x = _unit(x) * (1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 0.5) * t
                                         + rng.uniform(0, 2 * np.pi)))
        x += 0.15 * _unit(_filt(rng.standard_normal(n), sr, "low", 1500))
    elif kind == "pump":
        f_base = rng.uniform(49.8, 50.2)
        x = np.zeros(n)
        for h in range(1, 21):
            x += rng.uniform(0.5, 1.5) / h * np.sin(2 * np.pi * f_base * h * t
                                                    + rng.uniform(0, 2 * np.pi))
        x = _unit(x) + 0.1 * rng.standard_normal(n)
    elif kind == "crowd":
        x = _filt(rng.standard_normal(n), sr, "band", [300, 3400])
        env = _unit(_filt(rng.standard_normal(n), sr, "low", 6))
        x = x * np.exp(0.6 * env)
    else:
        raise ValueError(f"unknown noise type: {kind!r}")
    return _unit(x)


def _false_events(buf: np.ndarray, sr: int, t_splash: float, dt: float,
                  rng: np.random.Generator, no_echo: bool = False) -> tuple[list[float], list[float]]:
    """Stone-on-wall clacks (before the splash, with a weak echo) and splash-like clicks."""
    clacks: list[float] = []
    for _ in range(int(rng.integers(1, 4))):
        t_c = float(rng.uniform(0.2, t_splash - 0.15))
        n = int(0.04 * sr)
        t = np.arange(n) / sr
        w = _filt(rng.standard_normal(n) * np.exp(-t / 0.006), sr, "band", [800, 5000])
        w += 0.5 * np.sin(2 * np.pi * rng.uniform(2000, 3000) * t) * np.exp(-t / 0.01)
        w /= np.max(np.abs(w))
        a = float(rng.uniform(0.2, 0.8))
        _place(buf, w, t_c, sr, a)
        if not no_echo:  # a recording with no echo has no echo of the clack either
            _place(buf, _filt(w, sr, "low", 3000), t_c + dt, sr, 0.4 * a)
        clacks.append(round(t_c, 3))
    clicks: list[float] = []
    for _ in range(int(rng.integers(1, 4))):
        for _try in range(20):
            t_k = float(rng.uniform(0.2, DURATION_S - 0.3))
            if not (t_splash - 0.1 <= t_k <= t_splash + 0.5):
                break
        n = int(rng.uniform(0.002, 0.005) * sr)
        w = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.3 * n))
        w /= np.max(np.abs(w))
        _place(buf, w, t_k, sr, float(rng.uniform(0.3, 1.0)))
        clicks.append(round(t_k, 3))
    return clacks, clicks


def make_recording_full(depth_m: float, temp_c: float, snr_db: float, noise: str = "white",
                        sr: int = 16000, seed: int = 0, *, echo_atten: float = 0.5,
                        no_echo: bool = False, false_events: bool = False,
                        ) -> tuple[np.ndarray, dict, dict]:
    """Return (audio float32 in [-1,1], meta, labels). Fully determined by the arguments."""
    if noise not in NOISE_TYPES:
        raise ValueError(f"noise must be one of {NOISE_TYPES}")
    rng = np.random.default_rng(seed)
    n = int(DURATION_S * sr)
    t_splash = float(rng.uniform(1.0, 5.0))
    dt = 2.0 * depth_m / _c(temp_c)
    splash = _splash(sr, rng)

    clean = np.zeros(n)
    _place(clean, splash, t_splash, sr, 1.0)
    events = [{"type": "splash", "t_s": round(t_splash, 6)}]
    amp, k = 1.0, 1
    win = int(SNR_WINDOW_S * sr)
    echo_power: list[float] = []   # clean power of each echo over the same 0.3 s window
    while not no_echo:
        t_k = t_splash + k * dt
        amp *= echo_atten * float(rng.uniform(0.8, 1.2))
        if amp < SYNTH_MIN_AMP or t_k >= DURATION_S - 0.05:
            break
        w = _echo_wave(splash, sr, k, rng)
        _place(clean, w, t_k, sr, amp)
        events.append({"type": "echo", "t_s": round(t_k, 6)})
        echo_power.append(amp ** 2 * float(np.sum(w[:win] ** 2)) / win)
        k += 1

    i_s = int(t_splash * sr)
    p_sig = float(np.mean(clean[i_s: i_s + int(SNR_WINDOW_S * sr)] ** 2))
    clacks, clicks = (_false_events(clean, sr, t_splash, dt, rng, no_echo)
                      if false_events else ([], []))
    scale = np.sqrt(p_sig / 10 ** (snr_db / 10))
    for ev, pe in zip(events[1:], echo_power):  # per-echo SNR vs the (broadband) noise power
        ev["echo_snr_db"] = round(float(10 * np.log10(pe / scale ** 2)), 1)
    mix = clean + scale * _noise(noise, n, sr, rng)
    audio = (mix * (0.9 / np.max(np.abs(mix)))).astype(np.float32)

    notes = f"snr_db={snr_db:.1f}; noise={noise}; seed={seed}; echo_atten={echo_atten:.2f}"
    if len(events) > 1:
        notes += f"; echo1_snr_db={events[1]['echo_snr_db']}"
    if no_echo:
        notes += "; no_echo"
    if false_events:
        notes += f"; clacks={','.join(map(str, clacks))}; clicks={','.join(map(str, clicks))}"
    rid = f"rec_{seed:04d}"
    meta = {"id": rid, "wav": f"{rid}.wav", "sample_rate": sr, "temp_c": float(temp_c),
            "true_depth_m": round(float(depth_m), 3), "location": "synthetic",
            "noise_condition": NOISE_CONDITION[noise], "source": "synthetic", "notes": notes}
    return audio, meta, {"events": events}


def make_recording_with_splash(depth_m: float, temp_c: float, snr_db: float, noise: str,
                               splash_wave: np.ndarray, sr: int = 16000, seed: int = 0,
                               *, echo_atten: float = 0.5, max_echoes: int = 3,
                               disturbance: bool = True) -> tuple[np.ndarray, dict, dict]:
    """Synthesize one recording using a supplied waveform for its splash and echoes."""
    if noise not in NOISE_TYPES:
        raise ValueError(f"noise must be one of {NOISE_TYPES}")
    splash = np.asarray(splash_wave, dtype=np.float64).reshape(-1)
    if splash.size < 32 or not np.all(np.isfinite(splash)):
        raise ValueError("splash_wave must contain at least 32 finite samples")
    peak = float(np.max(np.abs(splash)))
    if peak <= 0.0:
        raise ValueError("splash_wave must not be silent")
    if max_echoes < 0:
        raise ValueError("max_echoes must be non-negative")
    splash = splash / peak

    rng = np.random.default_rng(seed)
    n = int(DURATION_S * sr)
    t_splash = float(rng.uniform(1.0, 5.0))
    dt = 2.0 * depth_m / _c(temp_c)
    clean = np.zeros(n)
    _place(clean, splash, t_splash, sr, 1.0)
    events = [{"type": "splash", "t_s": round(t_splash, 6)}]
    echo_power: list[float] = []
    amp = 1.0
    win = int(SNR_WINDOW_S * sr)
    for k in range(1, max_echoes + 1):
        t_echo = t_splash + k * dt
        amp *= echo_atten * float(rng.uniform(0.8, 1.2))
        if amp < SYNTH_MIN_AMP or t_echo >= DURATION_S - 0.05:
            break
        wave = _echo_wave(splash, sr, k, rng)
        _place(clean, wave, t_echo, sr, amp)
        events.append({"type": "echo", "t_s": round(t_echo, 6)})
        echo_power.append(amp ** 2 * float(np.sum(wave[:win] ** 2)) / win)

    i_splash = int(t_splash * sr)
    power = float(np.mean(clean[i_splash:i_splash + win] ** 2))
    scale = np.sqrt(power / 10 ** (snr_db / 10))
    for event, event_power in zip(events[1:], echo_power):
        event["echo_snr_db"] = round(float(10 * np.log10(event_power / scale ** 2)), 1)
    background = scale * _noise(noise, n, sr, rng)
    disturbance_event = None
    if disturbance:
        # A short, quiet handling/room bump, well separated from the splash sequence.
        t_disturbance = float(rng.uniform(0.35, max(0.36, t_splash - 0.45)))
        count = max(16, int(0.018 * sr))
        bump = _filt(rng.standard_normal(count), sr, "band", [180.0, 1800.0])
        bump *= np.sin(np.linspace(0.0, np.pi, count))
        bump /= np.max(np.abs(bump)) + 1e-12
        _place(background, bump, t_disturbance, sr, scale * 1.8)
        disturbance_event = {"type": "disturbance", "t_s": round(t_disturbance, 6), "level": "faint"}
    mix = clean + background
    audio = (mix * (0.9 / np.max(np.abs(mix)))).astype(np.float32)
    notes = f"snr_db={snr_db:.1f}; noise={noise}; seed={seed}; echo_atten={echo_atten:.2f}; splash_source=user_provided_sample"
    if len(events) > 1:
        notes += f"; echo1_snr_db={events[1]['echo_snr_db']}"
    meta = {"id": f"rec_{seed:04d}", "wav": f"rec_{seed:04d}.wav", "sample_rate": sr,
            "temp_c": float(temp_c), "true_depth_m": round(float(depth_m), 3),
            "location": "synthetic", "noise_condition": NOISE_CONDITION[noise],
            "source": "synthetic", "notes": notes}
    if disturbance_event is not None:
        events.append(disturbance_event)
    return audio, meta, {"events": events}


def make_recording(depth_m: float, temp_c: float, snr_db: float, noise: str = "white",
                   sr: int = 16000, seed: int = 0, **kwargs) -> tuple[np.ndarray, dict]:
    """Contract signature. Extra keyword-only options: echo_atten, no_echo, false_events."""
    audio, meta, _ = make_recording_full(depth_m, temp_c, snr_db, noise, sr, seed, **kwargs)
    return audio, meta


def save_recording(out_dir: str | Path, rec_id: str, audio: np.ndarray, meta: dict,
                   labels: dict, labels_dir: str | Path | None = None) -> None:
    """Write rec_<id>.wav (16-bit PCM), .json and .labels.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lab = Path(labels_dir) if labels_dir else out
    lab.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "id": rec_id, "wav": f"{rec_id}.wav"}
    pcm = np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16)
    wavfile.write(out / f"{rec_id}.wav", meta["sample_rate"], pcm)
    (out / f"{rec_id}.json").write_text(json.dumps(meta, indent=2))
    (lab / f"{rec_id}.labels.json").write_text(json.dumps(labels))
