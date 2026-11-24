"""ML detector integration point. Replace this stub when the model arrives."""

from . import Event


def detect_events(x, sr, model_path: str) -> list[Event]:
    del x, sr, model_path
    raise NotImplementedError("ML detector is pending; use detector='threshold' in Phase A")
