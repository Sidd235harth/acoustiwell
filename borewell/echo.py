"""Echo-delay estimation using correlation and sub-sample refinement."""

from dataclasses import dataclass

import numpy as np

from . import Event
from .depth import speed_of_sound

@dataclass(frozen=True)
class EchoConfig:
    """Frozen detector thresholds; values are held constant for the current evaluation."""

    # name                         value        meaning
    min_depth_m: float = 10.0                   # earliest supported echo delay, converted by c(T)
    max_depth_m: float = 120.0                  # reject estimates beyond synthetic project range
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
    spacing_tolerance_s: float = 0.02            # absolute spacing tolerance
    spacing_tolerance_fraction: float = 0.10     # relative spacing tolerance
    periodic_start_s: float = 0.10               # start autocorrelation after splash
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
MAX_DEPTH_M = ECHO_CONFIG.max_depth_m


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


def validate_echo_events(x: np.ndarray, sr: int, events: list[Event], temp_c: float
                         ) -> tuple[list[Event], bool]:
    """Keep correlated, significant detector events after the supported minimum lag."""
    splashes = [event for event in events if event.type == "splash"]
    if not splashes:
        return [], len(events) > ECHO_CONFIG.max_candidate_events
    audio = np.asarray(x, dtype=float).reshape(-1)
    splash = splashes[0]
    excessive = len(events) > ECHO_CONFIG.max_candidate_events
    if excessive:
        return [], True
    splash_i = int(round(splash.t_s * sr))
    template, offset = _splash_template(audio, splash_i, sr)
    min_delay = 2 * ECHO_CONFIG.min_depth_m / speed_of_sound(temp_c)
    accepted = []
    weak = []
    for event in events:
        delay = event.t_s - splash.t_s
        if event.type != "echo" or delay < min_delay:
            continue
        event_i = int(round(event.t_s * sr))
        correlation = _candidate_correlation(audio, template, offset, splash_i, event_i, sr)
        contrast = _candidate_contrast(audio, template, offset, event_i, sr)
        _, periodic = _periodic_evidence(audio, splash_i, delay, sr)
        ordinary_match = (correlation >= ECHO_CONFIG.min_echo_correlation and
                          contrast >= ECHO_CONFIG.minimum_contrast)
        repeated_match = (correlation >= ECHO_CONFIG.weak_correlation and
                          contrast >= ECHO_CONFIG.weak_contrast and
                          periodic >= ECHO_CONFIG.min_periodic_correlation)
        if (correlation >= ECHO_CONFIG.spacing_correlation and
                contrast > ECHO_CONFIG.spacing_contrast):
            weak.append(Event("echo", event.t_s, correlation))
        if ordinary_match or repeated_match:
            accepted.append(Event("echo", event.t_s, correlation))
    if len(weak) >= ECHO_CONFIG.minimum_spacing_events:
        gaps = np.diff([event.t_s for event in weak])
        median_gap = float(np.median(gaps))
        tolerance = max(ECHO_CONFIG.spacing_tolerance_s,
                        ECHO_CONFIG.spacing_tolerance_fraction * median_gap)
        if median_gap > 0 and np.max(np.abs(gaps - median_gap)) <= tolerance:
            accepted = weak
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


def estimate_delay(x: np.ndarray, sr: int, events: list[Event]) -> tuple[float, int, float]:
    delay, count, quality, _, _ = estimate_delay_with_status(x, sr, events, 20.0)
    return delay, count, quality
