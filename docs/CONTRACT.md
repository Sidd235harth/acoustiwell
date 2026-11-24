## SHARED CONTRACT v1

### Project
A sensor unit (ESP32 + INMP441 I2S mic) sits at a borewell mouth and records a dropped stone's splash and the echo that follows. Software finds splash and echo times, computes water depth, gives a confidence score, and shows results on a Streamlit dashboard. We compare a threshold detector with an ML detector under different noise levels. College mini project (AI&ML dept).

### Physics (fixed)
- Speed of sound: c = 331.3 + 0.606 * T_celsius (m/s)
- Primary method (echo): depth d = c * dt / 2, where dt = time between the splash and its first echo.
- Optional cross-check (free-fall): T = sqrt(2d/g) + d/c, with g = 9.81, where T is release to splash heard. Release is silent, so this needs a trigger and is optional.
- Sensitivity: 1 ms error in dt is about 17 cm of depth error. Estimate dt by correlation with sub-sample interpolation, not by picking onsets by eye.

### Audio and files
- Mono, 16 kHz, 16-bit PCM WAV; floats in code are float32 in [-1, 1]. Recording window is 10 s around one drop.
- Folders: `borewell/`, `app/streamlit_app.py`, `data/raw/`, `data/synthetic/`, `data/labels/`, `models/`, `results/`, `tests/`, `firmware/esp32_mic/`, `docs/`.
- Metadata JSON has `id`, `wav`, `sample_rate`, `temp_c`, optional `true_depth_m`, `location`, `noise_condition` (quiet, traffic, pump, crowd, other), `source` (real or synthetic), and `notes`.
- Labels JSON: `{"events": [{"type": "splash", "t_s": 2.413}, {"type": "echo", "t_s": 2.607}]}`; echoes are time ordered.
- Detector output: `{ "id": "rec_0001", "detector": "threshold", "events": [{"type": "splash", "t_s": 2.413, "strength": 0.92}] }`; strength is 0..1.
- Result: `{ "id": "rec_0001", "detector": "threshold", "depth_m": 33.1, "delay_s": 0.1930, "c_mps": 346.6, "confidence": 0.82, "echo_count": 3, "method": "echo", "freefall_depth_m": null, "flags": [] }`; method is echo, freefall, or fused. Flags include low_snr, single_echo, no_echo, detectors_disagree.

### Python signatures (`borewell/`)
```python
@dataclass
class Event: type: str; t_s: float; strength: float
def load_wav(path) -> tuple[np.ndarray, int]
def load_meta(path) -> dict
def preprocess(x: np.ndarray, sr: int, band=(100, 7000)) -> np.ndarray
def detect_events(x, sr, **cfg) -> list[Event]
def detect_events(x, sr, model_path: str) -> list[Event]  # ML
def estimate_delay(x, sr, events) -> tuple[float, int, float]
def speed_of_sound(temp_c: float) -> float
def depth_from_delay(delay_s: float, temp_c: float) -> float
def depth_from_freefall(total_time_s: float, temp_c: float) -> float
def score(quality, echo_count, snr_db, spacing_error, agreement) -> float
def analyze(wav_path, meta_path, detector="threshold") -> dict
def make_recording(depth_m, temp_c, snr_db, noise="white", sr=16000, seed=0) -> tuple[np.ndarray, dict]
```

### Stack and style
Python 3.11, numpy, scipy, soundfile, pandas, scikit-learn, streamlit, plotly, pyserial, pytest. Optional torch for a small CNN. Type hints, short functions, no hidden global state.

### Targets
Median depth error under 3% on test recordings; report actual numbers per noise condition.
