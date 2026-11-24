"""Depth calculations from echo delay and optional free-fall timing."""

import math


def speed_of_sound(temp_c: float) -> float:
    return 331.3 + 0.606 * float(temp_c)


def depth_from_delay(delay_s: float, temp_c: float) -> float:
    if delay_s < 0:
        raise ValueError("delay_s must be nonnegative")
    return speed_of_sound(temp_c) * delay_s / 2


def depth_from_freefall(total_time_s: float, temp_c: float) -> float:
    """Solve T = sqrt(2d/g) + d/c using a stable quadratic in sqrt(d)."""
    if total_time_s < 0:
        raise ValueError("total_time_s must be nonnegative")
    c = speed_of_sound(temp_c)
    g = 9.81
    # Let y=sqrt(d): y²/c + sqrt(2/g)y - T = 0.
    a = 1 / c
    b = math.sqrt(2 / g)
    y = (2 * total_time_s) / (b + math.sqrt(b * b + 4 * a * total_time_s)) if total_time_s else 0.0
    return y * y
