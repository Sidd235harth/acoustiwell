"""Confidence scoring."""

import numpy as np


def score(quality: float, echo_count: int, snr_db: float, spacing_error: float, agreement: float) -> float:
    snr_term = float(np.clip((snr_db + 5) / 35, 0, 1))
    spacing_term = float(np.clip(1 - spacing_error, 0, 1))
    count_term = 1.0 if echo_count >= 2 else 0.6 if echo_count == 1 else 0.0
    return float(np.clip(0.3 * quality + 0.3 * spacing_term + 0.2 * snr_term + 0.2 * agreement, 0, 1) * count_term)
