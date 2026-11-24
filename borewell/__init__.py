"""Borewell acoustic depth estimation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    type: str
    t_s: float
    strength: float
