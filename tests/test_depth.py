import math

import pytest

from borewell.depth import depth_from_delay, depth_from_freefall, speed_of_sound


def test_speed_of_sound_at_twenty_celsius():
    assert speed_of_sound(20) == pytest.approx(343.42)


def test_echo_depth_round_trip():
    assert depth_from_delay(2 * 32.4 / speed_of_sound(27.5), 27.5) == pytest.approx(32.4)


@pytest.mark.parametrize("depth", [0.1, 1, 5, 20, 50, 100])
def test_freefall_quadratic_matches_brute_force(depth):
    c = speed_of_sound(20)
    elapsed = math.sqrt(2 * depth / 9.81) + depth / c
    estimate = depth_from_freefall(elapsed, 20)
    grid = [i / 1000 for i in range(1, int(depth * 2000))]
    brute = min(grid, key=lambda d: abs(math.sqrt(2 * d / 9.81) + d / c - elapsed))
    assert estimate == pytest.approx(brute, abs=0.002)
