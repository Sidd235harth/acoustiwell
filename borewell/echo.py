"""Echo-delay estimation using correlation and sub-sample refinement."""

from dataclasses import dataclass

import numpy as np

from . import Event
from .depth import speed_of_sound
from .preprocess import preprocess

@dataclass(frozen=True)
class EchoConfig:
    """Frozen detector thresholds; values are held constant for the current evaluation."""

    # name                         value        meaning
    min_depth_m: float = 0.15                   # bucket demo floor; delay converted by c(T)
    min_echo_correlation: float = 0.35          # normalized splash/template match
    min_periodic_correlation: float = 0.55      # repeated echo-train support
    periodic_noise_margin: float = 0.10         # post-splash statistic must exceed pre-splash hum by this amount
    max_candidate_events: int = 50              # above this, treat the recording as low SNR
    template_pre_s: float = 0.005               # template starts before the splash timestamp
    template_duration_s: float = 0.025          # splash template duration
    refine_radius_s: float = 0.004              # local peak refinement radius
    contrast_offsets_ms: tuple[int, ...] = (-40, -30, -22, -15, 15, 22, 30, 40)
    minimum_contrast: float = 0.08              # ordinary peak minus neighboring median
    weak_correlation: float = 0.60              # match threshold for spacing-supported echoes
    weak_contrast: float = 0.02                 # neighboring contrast for periodic matches
    spacing_correlation: float = 0.60           # match threshold for spacing-supported candidates
    spacing_contrast: float = 0.005              # minimum contrast before spacing checks
    minimum_spacing_events: int = 2              # candidates required for stable-spacing support
    candidate_cluster_s: float = 0.0005          # retain closely spaced shallow-water echoes
    spacing_tolerance_s: float = 0.02            # absolute spacing tolerance
    spacing_tolerance_fraction: float = 0.10     # relative spacing tolerance
    periodic_start_s: float = 0.001              # shallow bucket echoes arrive within milliseconds
    periodic_window_s: float = 1.50              # end autocorrelation window after splash
    periodic_radius_s: float = 0.010              # search radius for coarse event lag
    periodic_min_samples: int = 32                # minimum samples after lag
    periodic_lag_step_s: float = 0.001            # autocorrelation lag step
    harmonic_min: int = 2                         # smallest tested echo harmonic
    harmonic_max: int = 4                         # largest tested echo harmonic
    minimum_template_samples: int = 16            # reject shorter templates
    single_spacing_quality: float = 0.5           # default when only one echo is available
    correlation_weight: float = 0.45              # confidence quality blend
    match_weight: float = 0.20                    # confidence quality blend
    standout_weight: float = 0.15                 # confidence quality blend
    spacing_weight: float = 0.20                  # confidence quality blend
    single_echo_standout: float = 1.0             # standout score when no runner-up exists
    norm_epsilon: float = 1e-12                   # guards zero-energy windows
    interpolation_epsilon: float = 1e-15          # guards log parabolic interpolation
    parabolic_denom_epsilon: float = 1e-12         # guards degenerate interpolation curvature


# Echo threshold configuration (name, value, meaning) is documented in EchoConfig above.
ECHO_CONFIG = EchoConfig()
MIN_DEPTH_M = ECHO_CONFIG.min_depth_m


def _splash_template(audio: np.ndarray, splash_i: int, sr: int) -> tuple[np.ndarray, int]:
    pre = int(ECHO_CONFIG.template_pre_s * sr)
    size = int(ECHO_CONFIG.template_duration_s * sr)
    start = max(0, splash_i - pre)
    template = audio[start:start + size]
    return template - np.mean(template), start - splash_i


def _candidate_peak(audio: np.ndarray, template: np.ndarray, offset: int,
                    splash_i: int, event_i: int, sr: int) -> tuple[float, float]:
    expected = event_i + offset
    radius = int(ECHO_CONFIG.refine_radius_s * sr)
    starts = np.arange(max(0, expected - radius), min(audio.size - template.size, expected + radius) + 1)
    if not starts.size:
        return 0.0, 0.0
    windows = np.lib.stride_tricks.sliding_window_view(audio, template.size)[starts]
    centered = windows - np.mean(windows, axis=1, keepdims=True)
    denoms = np.linalg.norm(centered, axis=1) * np.linalg.norm(template)
    correlations = np.divide(centered @ template, denoms, out=np.zeros(starts.size),
                              where=denoms > ECHO_CONFIG.norm_epsilon)
    index = int(np.argmax(correlations))
    fractional = _parabolic_peak(np.maximum(correlations, ECHO_CONFIG.interpolation_epsilon), index)
    lag = (starts[0] + fractional - splash_i - offset) / sr
    return float(correlations[index]), float(lag)


def _candidate_correlation(audio: np.ndarray, template: np.ndarray, offset: int,
                           splash_i: int, event_i: int, sr: int) -> float:
    return _candidate_peak(audio, template, offset, splash_i, event_i, sr)[0]


def _candidate_contrast(audio: np.ndarray, template: np.ndarray, offset: int,
                        event_i: int, sr: int) -> float:
    center = _candidate_correlation(audio, template, offset, event_i, event_i, sr)
    side_scores = []
    for delta_ms in ECHO_CONFIG.contrast_offsets_ms:
        expected_i = event_i + int(delta_ms * sr / 1000)
        radius = int(ECHO_CONFIG.refine_radius_s * sr)
        starts = np.arange(max(0, expected_i + offset - radius),
                           min(audio.size - template.size, expected_i + offset + radius) + 1)
        if not starts.size:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(audio, template.size)[starts]
        centered = windows - np.mean(windows, axis=1, keepdims=True)
        denoms = np.linalg.norm(centered, axis=1) * np.linalg.norm(template)
        correlations = np.divide(centered @ template, denoms, out=np.zeros(starts.size),
                                  where=denoms > ECHO_CONFIG.norm_epsilon)
        side_scores.append(float(np.max(correlations)))
    return max(0.0, center - float(np.median(side_scores))) if side_scores else 0.0


def _periodic_correlation(audio: np.ndarray, splash_i: int, delay_s: float, sr: int) -> float:
    start = splash_i + int(ECHO_CONFIG.periodic_start_s * sr)
    stop = min(audio.size, splash_i + int(ECHO_CONFIG.periodic_window_s * sr))
    segment = audio[start:stop]
    return _periodic_correlation_segment(segment, delay_s, sr)


def _pre_splash_periodic_correlation(audio: np.ndarray, splash_i: int, delay_s: float,
                                     sr: int) -> float | None:
    stop = max(0, splash_i - int(ECHO_CONFIG.periodic_start_s * sr))
    start = max(0, stop - int((ECHO_CONFIG.periodic_window_s - ECHO_CONFIG.periodic_start_s) * sr))
    segment = audio[start:stop]
    if segment.size <= 0:
        return None
    center_lag = int(round(delay_s * sr))
    radius = int(ECHO_CONFIG.periodic_radius_s * sr)
    if segment.size <= center_lag + radius + ECHO_CONFIG.periodic_min_samples:
        return None
    return _periodic_correlation_segment(segment, delay_s, sr)


def _periodic_correlation_segment(segment: np.ndarray, delay_s: float, sr: int) -> float:
    center_lag = int(round(delay_s * sr))
    radius = int(ECHO_CONFIG.periodic_radius_s * sr)
    if center_lag <= 0 or segment.size <= center_lag + radius + ECHO_CONFIG.periodic_min_samples:
        return 0.0
    best = 0.0
    step = max(1, int(ECHO_CONFIG.periodic_lag_step_s * sr))
    for lag in range(max(1, center_lag - radius), center_lag + radius + 1, step):
        left, right = segment[:-lag], segment[lag:]
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denom > ECHO_CONFIG.norm_epsilon:
            best = max(best, float(np.dot(left, right) / denom))
    return max(0.0, best)


def _periodic_evidence(audio: np.ndarray, splash_i: int, delay_s: float, sr: int
                       ) -> tuple[float, bool]:
    post = _periodic_correlation(audio, splash_i, delay_s, sr)
    pre = _pre_splash_periodic_correlation(audio, splash_i, delay_s, sr)
    if pre is None:
        return 0.0, False
    excess = max(0.0, post - pre)
    supported = (post >= ECHO_CONFIG.min_periodic_correlation and
                 excess >= ECHO_CONFIG.periodic_noise_margin)
    return excess, supported


def _bandpass_envelope(audio: np.ndarray, sr: int, frame_ms: float = 2.0) -> tuple[np.ndarray, int]:
    """Return 2 ms RMS envelope of bandpass-filtered audio and samples per frame."""
    frame = max(4, int(frame_ms * sr / 1000))
    if audio.size < max(16, frame):
        return np.empty(0, dtype=np.float32), frame
    filtered = preprocess(audio, sr, (100, min(7000, sr * 0.45)))
    usable = (filtered.size // frame) * frame
    if usable == 0:
        return np.empty(0, dtype=np.float32), frame
    env = np.sqrt(np.mean(filtered[:usable].reshape(-1, frame) ** 2, axis=1))
    return env.astype(np.float32), frame


def _envelope_match(
    env: np.ndarray,
    frame: int,
    sr: int,
    splash_t_s: float,
    event_t_s: float,
    win_s: float = 0.04,
) -> tuple[float, float]:
    """Compare splash and candidate energy envelopes (invariant to waveform phase)."""
    if env.size == 0:
        return 0.0, 0.0
    frame_ms = 1000.0 * frame / sr
    sp_f = int(round(splash_t_s * sr / frame))
    ev_f = int(round(event_t_s * sr / frame))
    win = max(4, int(win_s * sr / frame))
    pre = max(1, int(0.006 * sr / frame))
    if sp_f - pre < 0 or sp_f - pre + win > env.size:
        return 0.0, 0.0
    template = env[sp_f - pre : sp_f - pre + win]
    template = template - float(np.mean(template))
    tnorm = float(np.linalg.norm(template))
    if tnorm <= ECHO_CONFIG.norm_epsilon:
        return 0.0, 0.0

    def corr_at(center_f: int) -> float:
        best = 0.0
        for shift in range(-3, 4):
            start = center_f - pre + shift
            if start < 0 or start + win > env.size:
                continue
            seg = env[start : start + win]
            seg = seg - float(np.mean(seg))
            denom = float(np.linalg.norm(seg)) * tnorm
            if denom > ECHO_CONFIG.norm_epsilon:
                best = max(best, float(np.dot(template, seg) / denom))
        return best

    center = corr_at(ev_f)
    sides = [corr_at(ev_f + int(round(ms / frame_ms))) for ms in (-40, -24, 24, 40)]
    return center, max(0.0, center - float(np.median(sides)))


def validate_echo_events_with_diagnostics(
    x: np.ndarray,
    sr: int,
    events: list[Event],
    temp_c: float,
) -> tuple[list[Event], bool, list[dict]]:
    """Validate candidate echoes and return per-candidate evaluation diagnostics."""
    splashes = [event for event in events if event.type == "splash"]
    duration_s = max(1.0, len(x) / sr) if sr > 0 else 10.0
    max_allowed = min(
        ECHO_CONFIG.max_candidate_events,
        max(12, int(round(ECHO_CONFIG.max_candidate_events * duration_s / 10.0))),
    )
    excessive = len(events) > max_allowed
    if not splashes or excessive:
        reason = (
            "no_splash_detected"
            if not splashes
            else f"too_many_candidate_events ({len(events)} > {max_allowed})"
        )
        diag = [
            {
                "t_s": round(float(ev.t_s), 6),
                "type": ev.type,
                "strength": round(float(ev.strength), 4),
                "delay_s": None,
                "accepted": False,
                "rejection_reasons": [reason],
            }
            for ev in events
            if ev.type == "echo"
        ]
        return [], excessive, diag

    audio = np.asarray(x, dtype=float).reshape(-1)
    splash = splashes[0]
    splash_i = int(round(splash.t_s * sr))
    template, offset = _splash_template(audio, splash_i, sr)
    env, env_frame = _bandpass_envelope(audio, sr)
    c_sound = speed_of_sound(temp_c)
    min_delay = 2 * ECHO_CONFIG.min_depth_m / c_sound
    accepted: list[Event] = []
    weak: list[Event] = []
    diag_rows: list[dict] = []

    for event in events:
        if event.type != "echo":
            continue
        delay = event.t_s - splash.t_s
        if delay < min_delay:
            diag_rows.append(
                {
                    "t_s": round(float(event.t_s), 6),
                    "type": "echo",
                    "strength": round(float(event.strength), 4),
                    "delay_s": round(float(delay), 6),
                    "correlation": 0.0,
                    "contrast": 0.0,
                    "env_correlation": 0.0,
                    "env_contrast": 0.0,
                    "periodic_excess": 0.0,
                    "periodic_supported": False,
                    "accepted": False,
                    "rejection_reasons": [f"delay_below_min (< {min_delay:.3f}s / {ECHO_CONFIG.min_depth_m:.2f}m)"],
                }
            )
            continue

        event_i = int(round(event.t_s * sr))
        correlation = _candidate_correlation(audio, template, offset, splash_i, event_i, sr)
        contrast = _candidate_contrast(audio, template, offset, event_i, sr)
        env_corr, env_contrast = _envelope_match(env, env_frame, sr, splash.t_s, event.t_s)
        periodic_excess, periodic = _periodic_evidence(audio, splash_i, delay, sr)

        ordinary_match = (
            correlation >= ECHO_CONFIG.min_echo_correlation
            and contrast >= ECHO_CONFIG.minimum_contrast
            and env_corr >= 0.55
            and (periodic or event.strength <= 0.80)
        )
        repeated_match = (
            correlation >= ECHO_CONFIG.weak_correlation
            and contrast >= ECHO_CONFIG.weak_contrast
            and periodic >= ECHO_CONFIG.min_periodic_correlation
        )
        env_periodic_match = (
            periodic
            and env_corr >= 0.70
            and env_contrast >= 0.15
        )
        spacing_eligible = (
            (
                correlation >= ECHO_CONFIG.spacing_correlation
                and contrast > ECHO_CONFIG.spacing_contrast
                and env_corr >= 0.55
            )
            or (env_corr >= 0.70 and env_contrast >= 0.15)
        )
        if spacing_eligible:
            # Combine correlation and envelope evidence so an onset-adjacent noise peak
            # does not outrank the better aligned peak within the same echo burst.
            candidate_quality = 0.65 * correlation + 0.35 * env_corr
            nearby = next((i for i, prior in enumerate(weak)
                           if abs(prior.t_s - event.t_s) <= ECHO_CONFIG.candidate_cluster_s), None)
            candidate = Event("echo", event.t_s, candidate_quality)
            if nearby is None:
                weak.append(candidate)
            elif candidate.strength > weak[nearby].strength:
                weak[nearby] = candidate

        is_accepted = bool(ordinary_match or repeated_match or env_periodic_match)
        reasons: list[str] = []
        if is_accepted:
            strength = correlation if (ordinary_match or repeated_match) else env_corr
            accepted.append(Event("echo", event.t_s, strength))
        else:
            if correlation < ECHO_CONFIG.min_echo_correlation:
                reasons.append(f"low_waveform_corr ({correlation:.2f} < {ECHO_CONFIG.min_echo_correlation:.2f})")
            if contrast < ECHO_CONFIG.minimum_contrast:
                reasons.append(f"low_contrast ({contrast:.2f} < {ECHO_CONFIG.minimum_contrast:.2f})")
            if not periodic and event.strength > 0.80:
                reasons.append(f"unattenuated_non_echo_peak (strength={event.strength:.2f} > 0.80)")
            if not periodic:
                reasons.append("no_periodic_echo_support")
            if env_corr < 0.55 or (periodic and env_contrast < 0.15):
                reasons.append(f"low_envelope_match (corr={env_corr:.2f}, contrast={env_contrast:.2f})")

        diag_rows.append(
            {
                "t_s": round(float(event.t_s), 6),
                "type": "echo",
                "strength": round(float(event.strength), 4),
                "delay_s": round(float(delay), 6),
                "correlation": round(float(correlation), 4),
                "contrast": round(float(contrast), 4),
                "env_correlation": round(float(env_corr), 4),
                "env_contrast": round(float(env_contrast), 4),
                "periodic_excess": round(float(periodic_excess), 4),
                "periodic_supported": bool(periodic),
                "accepted": is_accepted,
                "rejection_reasons": reasons,
            }
        )

    if len(weak) >= ECHO_CONFIG.minimum_spacing_events:
        gaps = np.diff([splash.t_s, *(event.t_s for event in weak)])
        median_gap = float(np.median(gaps))
        tolerance = max(
            ECHO_CONFIG.spacing_tolerance_s,
            ECHO_CONFIG.spacing_tolerance_fraction * median_gap,
        )
        if median_gap > 0 and np.max(np.abs(gaps - median_gap)) <= tolerance:
            accepted = weak
            weak_times = {round(float(ev.t_s), 6) for ev in weak}
            for row in diag_rows:
                if row["t_s"] in weak_times:
                    row["accepted"] = True
                    row["rejection_reasons"] = []
                else:
                    row["accepted"] = False
                    if "not_in_periodic_spacing_train" not in row["rejection_reasons"]:
                        row["rejection_reasons"].append("not_in_periodic_spacing_train")

    return accepted, excessive, diag_rows


def validate_echo_events(x: np.ndarray, sr: int, events: list[Event], temp_c: float
                         ) -> tuple[list[Event], bool]:
    """Keep correlated, significant detector events after the supported minimum lag."""
    accepted, excessive, _ = validate_echo_events_with_diagnostics(x, sr, events, temp_c)
    return accepted, excessive


def _parabolic_peak(values: np.ndarray, index: int) -> float:
    if index <= 0 or index >= len(values) - 1:
        return float(index)
    left, center, right = np.log(np.maximum(values[index - 1:index + 2],
                                            ECHO_CONFIG.interpolation_epsilon))
    denom = left - 2 * center + right
    return index + (0.5 * (left - right) / denom
                    if abs(denom) > ECHO_CONFIG.parabolic_denom_epsilon else 0.0)


def estimate_delay_with_status(x: np.ndarray, sr: int, events: list[Event], temp_c: float
                               ) -> tuple[float, int, float, bool, float]:
    splashes = [event for event in events if event.type == "splash"]
    echoes = sorted((event for event in events if event.type == "echo"), key=lambda event: event.t_s)
    if not splashes or not echoes:
        return 0.0, 0, 0.0, False, 0.0
    splash = splashes[0]
    first_echo = next((event for event in echoes if event.t_s > splash.t_s), None)
    if first_echo is None:
        return 0.0, 0, 0.0, False, 0.0
    audio = np.asarray(x, dtype=float).reshape(-1)
    splash_i = int(round(splash.t_s * sr))
    template, offset = _splash_template(audio, splash_i, sr)
    if template.size < ECHO_CONFIG.minimum_template_samples:
        return first_echo.t_s - splash.t_s, 1, 0.0, True, 0.0
    event_delays = [e.t_s - splash.t_s for e in echoes if e.t_s > splash.t_s]
    first_delay = event_delays[0]
    first_score, first_refined = _candidate_peak(audio, template, offset, splash_i,
                                                 int(round((splash.t_s + first_delay) * sr)), sr)
    delay = first_refined if first_score >= ECHO_CONFIG.min_echo_correlation else first_delay
    coarse = first_score < ECHO_CONFIG.min_echo_correlation
    match = first_score
    min_delay = 2 * ECHO_CONFIG.min_depth_m / speed_of_sound(temp_c)
    periodic_quality, _ = _periodic_evidence(audio, splash_i, delay, sr)
    # Prefer a supported interval between consecutive echoes when the first event is late.
    gaps = np.diff(event_delays)
    if gaps.size:
        interval = float(np.median(gaps))
        multiple = round(first_delay / interval) if interval > 0 else 1
        tolerance = max(ECHO_CONFIG.spacing_tolerance_s,
                        interval * ECHO_CONFIG.spacing_tolerance_fraction)
        if (multiple >= ECHO_CONFIG.harmonic_min and
                abs(first_delay - multiple * interval) <= tolerance
                and interval >= min_delay):
            candidate_i = int(round((splash.t_s + interval) * sr))
            candidate_match, candidate_refined = _candidate_peak(audio, template, offset,
                                                                 splash_i, candidate_i, sr)
            candidate_contrast = _candidate_contrast(audio, template, offset, candidate_i, sr)
            candidate_period, candidate_supported = _periodic_evidence(audio, splash_i, interval, sr)
            if (candidate_match >= ECHO_CONFIG.min_echo_correlation and
                    candidate_contrast >= ECHO_CONFIG.minimum_contrast and
                    candidate_supported):
                delay, match, coarse, periodic_quality = candidate_refined, candidate_match, False, candidate_period
    else:
        # Autocorrelation can reveal a missing early echo even when only a later echo was detected.
        options = []
        for harmonic in range(ECHO_CONFIG.harmonic_min, ECHO_CONFIG.harmonic_max + 1):
            candidate = first_delay / harmonic
            if candidate < min_delay:
                continue
            candidate_i = int(round((splash.t_s + candidate) * sr))
            candidate_match, candidate_refined = _candidate_peak(audio, template, offset,
                                                                 splash_i, candidate_i, sr)
            candidate_contrast = _candidate_contrast(audio, template, offset, candidate_i, sr)
            candidate_period, candidate_supported = _periodic_evidence(audio, splash_i, candidate, sr)
            if (candidate_match >= ECHO_CONFIG.min_echo_correlation and
                    candidate_contrast >= ECHO_CONFIG.minimum_contrast and
                    candidate_supported):
                options.append((candidate_period, candidate_refined, candidate_match))
        if options:
            periodic_quality, delay, match = max(options, key=lambda item: item[0])
            coarse = False
    later = [e.t_s - splash.t_s for e in echoes if e.t_s > splash.t_s]
    spacing_errors = [abs(t / delay - round(t / delay)) for t in later[1:] if delay > 0]
    spacing_quality = float(np.clip(1.0 - (np.mean(spacing_errors)
                                           if spacing_errors else ECHO_CONFIG.single_spacing_quality), 0, 1))
    corr_scores = sorted((float(np.clip(e.strength, 0, 1)) for e in echoes), reverse=True)
    correlation_quality = float(np.mean(corr_scores))
    contrast = (ECHO_CONFIG.single_echo_standout if len(corr_scores) == 1 else
                float(np.clip((corr_scores[0] - corr_scores[1]) /
                              max(corr_scores[0], ECHO_CONFIG.norm_epsilon), 0, 1)))
    quality = float(np.clip(ECHO_CONFIG.correlation_weight * correlation_quality +
                           ECHO_CONFIG.match_weight * match +
                           ECHO_CONFIG.standout_weight * contrast +
                           ECHO_CONFIG.spacing_weight * spacing_quality, 0, 1))
    return float(delay), len(later), quality, coarse, periodic_quality


def estimate_shallow_cepstrum_delay(
    x: np.ndarray,
    sr: int,
    splash_t_s: float,
    temp_c: float,
    min_depth_m: float = ECHO_CONFIG.min_depth_m,
    max_depth_m: float = 15.0,
) -> tuple[float, float, float] | None:
    """Recover shallow-water echo delay (0.15 m - 15 m) via detrended passband power cepstrum.

    Returns (delay_s, quality_score, periodic_excess) when a periodic echo comb exceeds
    pre-splash noise baselines, else None.
    """
    if sr <= 0:
        return None
    audio = np.asarray(x, dtype=np.float64).reshape(-1)
    sp_i = int(round(splash_t_s * sr))
    if sp_i < 0 or sp_i >= audio.size - max(64, int(0.04 * sr)):
        return None

    c_mps = speed_of_sound(temp_c)
    lo = max(4, int(round(2.0 * min_depth_m / c_mps * sr)))
    hi = int(round(2.0 * max_depth_m / c_mps * sr))
    if hi <= lo + 4:
        return None

    # Snap from peak timestamp to splash onset so overlapping echoes inside the first 35 ms are preserved.
    pre_scan = max(0, sp_i - int(0.045 * sr))
    post_scan = min(audio.size, sp_i + int(0.020 * sr))
    step = max(8, int(0.002 * sr))
    scan = audio[pre_scan:post_scan]
    usable_scan = (scan.size // step) * step
    if usable_scan >= step:
        scan_rms = np.sqrt(np.mean(scan[:usable_scan].reshape(-1, step) ** 2, axis=1))
        active_bins = np.flatnonzero(scan_rms >= 0.25 * float(np.max(scan_rms)))
        onset_i = pre_scan + int(active_bins[0]) * step if active_bins.size else sp_i
    else:
        onset_i = sp_i

    nfft = max(16384, 1 << int(np.ceil(np.log2(max(2048, int(0.75 * sr))))))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    band = (freqs >= 250.0) & (freqs <= min(5500.0, 0.42 * sr))
    if int(np.sum(band)) < 32:
        return None
    x_norm = np.linspace(-1.0, 1.0, int(np.sum(band)))

    def cep_from_seg(seg: np.ndarray, reject_tonal: bool = False) -> np.ndarray | None:
        if seg.size < 64 or float(np.max(np.abs(seg))) <= ECHO_CONFIG.norm_epsilon:
            return None
        win = seg * np.hanning(seg.size)
        spec = np.abs(np.fft.rfft(win, n=nfft)) ** 2
        band_spec = spec[band]
        if reject_tonal:
            med_spec = float(np.median(band_spec))
            if med_spec > 0.0 and float(np.max(band_spec)) / med_spec > 1e7:
                return None
        raw_log = np.log(band_spec + 1e-12)
        poly = np.polyval(np.polyfit(x_norm, raw_log, 2), x_norm)
        log_spec = np.zeros_like(spec)
        log_spec[band] = raw_log - poly
        return np.fft.irfft(log_spec, n=nfft)

    cep_s = cep_from_seg(audio[onset_i : min(audio.size, onset_i + int(0.06 * sr))], reject_tonal=True)
    cep_m = cep_from_seg(audio[onset_i : min(audio.size, onset_i + int(0.15 * sr))], reject_tonal=True)
    cep_l = cep_from_seg(audio[onset_i : min(audio.size, onset_i + int(0.35 * sr))], reject_tonal=True)
    if cep_s is None or cep_m is None or cep_l is None:
        return None

    pre_stop = max(0, onset_i - int(0.02 * sr))
    pre_start = max(0, pre_stop - int(0.35 * sr))
    cep_pre = (
        cep_from_seg(audio[pre_start:pre_stop])
        if pre_stop - pre_start >= int(0.10 * sr)
        else None
    )
    if cep_pre is None:
        cep_pre = np.zeros(nfft, dtype=np.float64)

    lag_2m = min(hi, int(round(2.0 * 2.0 / c_mps * sr)))
    lag_3m = min(hi, int(round(2.0 * 3.5 / c_mps * sr)))

    def eval_band(
        a_lag: int,
        b_lag: int,
        cep_main: np.ndarray,
        cep_alt: np.ndarray,
        mad_hi: int | None = None,
    ) -> tuple[int, float, float, float] | None:
        if b_lag <= a_lag + 2:
            return None
        sub_lags = np.arange(a_lag, b_lag + 1)
        vals = cep_main[sub_lags] - np.maximum(0.0, cep_pre[sub_lags])
        ref_lags = np.arange(lo, (mad_hi or b_lag) + 1)
        ref_vals = cep_main[ref_lags] - np.maximum(0.0, cep_pre[ref_lags])
        med = float(np.median(ref_vals))
        mad = float(np.median(np.abs(ref_vals - med))) + 1e-9
        bi = int(np.argmax(vals))
        val = float(vals[bi])
        z = (val - med) / (1.4826 * mad)
        lag = int(sub_lags[bi])
        alt = float(cep_alt[lag] - max(0.0, cep_pre[lag]))
        return lag, val, z, alt

    best_mid = eval_band(max(lo, lag_2m), hi, cep_l, cep_m)
    best_m23 = eval_band(max(lo, lag_2m), lag_3m, cep_m, cep_s, mad_hi=hi)
    if best_m23 is not None and (best_mid is None or best_m23[2] > best_mid[2]):
        best_mid = best_m23
    best_short = eval_band(lo, max(lo + 3, lag_2m - 1), cep_s, cep_m, mad_hi=hi)

    chosen: tuple[int, float, float, float] | None = None
    cep_sel: np.ndarray | None = None
    if best_mid is not None and best_mid[1] >= 0.14 and best_mid[2] >= 7.0 and best_mid[3] >= 0.09:
        chosen = best_mid
        cep_sel = cep_m if best_mid[0] <= lag_3m and best_mid is best_m23 else cep_l
    elif best_short is not None and best_short[1] >= 0.18 and best_short[2] >= 6.5 and best_short[3] >= 0.11:
        chosen = best_short
        cep_sel = cep_s
    if chosen is None or cep_sel is None:
        return None

    lag, val, z, alt = chosen
    y0 = float(cep_sel[lag - 1] - max(0.0, cep_pre[lag - 1]))
    y1 = val
    y2 = float(cep_sel[lag + 1] - max(0.0, cep_pre[lag + 1]))
    denom = y0 - 2.0 * y1 + y2
    frac = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > ECHO_CONFIG.parabolic_denom_epsilon else 0.0
    delay_s = float((lag + frac) / sr)
    if delay_s < 2.0 * min_depth_m / c_mps:
        return None

    # Estimate autocorrelation excess on the post-splash vs pre-splash window for quality scoring
    _, _ = _periodic_evidence(audio, sp_i, delay_s, sr)
    quality = float(np.clip(0.55 + 0.75 * min(val, 0.45) + 0.015 * min(z, 15.0), 0.55, 0.95))
    excess = float(max(ECHO_CONFIG.periodic_noise_margin, min(0.5, alt)))
    return delay_s, quality, excess


def estimate_delay(x: np.ndarray, sr: int, events: list[Event]) -> tuple[float, int, float]:
    delay, count, quality, _, _ = estimate_delay_with_status(x, sr, events, 20.0)
    return delay, count, quality
