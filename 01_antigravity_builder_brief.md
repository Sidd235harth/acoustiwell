## CURRENT PHASE: A (waiting period, about 10 to 15 days)
The sensor hardware has not arrived yet, so there are no real recordings. Phase B (real data) will be added later as a separate update; do not start it.

Your Phase A goal: steps 1 to 8 of your scope, using synthetic data only. Do not wait for hardware. Use stubs for `detect_ml.py`. Finish when Gate 2 passes (synthetic round trip gives depth within 2% at SNR of 20 dB or more). Include at least one no-echo recording to check that the app shows a clear "no_echo" flag instead of a wrong depth.

# BRIEF: Antigravity IDE (main builder)

You are the main builder of the software repo. The leader (a separate Claude chat) designs the architecture and reviews your work. You read and edit the repo directly.

## Your scope
Build the `borewell/` package, tests, and the Streamlit app, in this order:
1. Repo skeleton, `docs/CONTRACT.md` (copy of the contract below), and a short `AGENTS.md` (rules: follow the contract, small commits, run pytest, never edit the contract).
2. `io.py`, `preprocess.py`.
3. `depth.py` with unit tests (speed of sound at 20 C is about 343.4 m/s; free-fall quadratic checked against brute force).
4. `detect_threshold.py` (baseline: band-pass, energy envelope, adaptive threshold, peak picking; returns splash then echoes).
5. `echo.py`: estimate dt by autocorrelation of the post-splash signal, refine with GCC-PHAT, parabolic sub-sample interpolation. Check that later echoes sit near 2*dt and 3*dt. Return quality 0..1.
6. `confidence.py`. Initial formula: 0.3*peak quality + 0.3*echo spacing consistency + 0.2*SNR term + 0.2*detector agreement. Tune later with the leader.
7. `pipeline.py` (`analyze`) and a CLI: `python -m borewell.pipeline <wav> <meta.json> --detector threshold`.
8. `app/streamlit_app.py` with three pages:
   - Analyze: upload WAV + metadata (or pick from data/), show waveform with detected events marked, depth, delay, confidence, flags.
   - Compare: read `results/compare.csv` and show threshold vs ML depth error and F1 by noise condition.
   - History: table of past results with CSV download.
9. Integrate `detect_ml.py` when it arrives from the ML account (it follows the same signature). Use a stub until then.

## Do not do
- Do not train ML models (another account does that).
- Do not write firmware.
- Do not change file formats or signatures.

## Working rules
- Work on a branch per step (e.g. feat/depth, feat/echo). Commit after each step.
- Test against synthetic data from `data/synthetic/` as soon as it is available (the test/synthetic account supplies `synthetic.py`).
- At the end of each step, give a checkpoint and list the exact commands to run the tests.

## SHARED CONTRACT v1 (do not change; flag needed changes in your checkpoint)

### Project
A sensor unit (ESP32 + INMP441 I2S mic) sits at a borewell mouth and records a dropped stone's splash and the echo that follows. Software finds splash and echo times, computes water depth, gives a confidence score, and shows results on a Streamlit dashboard. We compare a threshold detector with an ML detector under different noise levels. College mini project (AI&ML dept).

### Physics (fixed)
- Speed of sound: c = 331.3 + 0.606 * T_celsius (m/s)
- Primary method (echo): depth d = c * dt / 2, where dt = time between the splash and its first echo (sound reflects at the borewell mouth, returns down, reflects off the water, and comes back up, so the extra path is 2d).
- Optional cross-check (free-fall): T = sqrt(2d/g) + d/c, with g = 9.81, T = release to splash heard. Quadratic in sqrt(d). Release is silent, so this needs a trigger and is optional.
- Sensitivity: 1 ms error in dt is about 17 cm of depth error. Estimate dt by correlation with sub-sample interpolation, not by picking onsets by eye.

### Audio
- Mono, 16 kHz, 16-bit PCM WAV. Floats in code are float32 in [-1, 1].
- Recording window: 10 s around one drop.

### Files (folders)
```
borewell/            python package (see signatures)
app/streamlit_app.py
data/raw/            real recordings: rec_<id>.wav + rec_<id>.json
data/synthetic/      generated recordings, same format
data/labels/         rec_<id>.labels.json (ground-truth events)
models/              trained ML models
results/             compare.csv and per-run results
tests/
firmware/esp32_mic/
docs/
```

### rec_<id>.json (metadata)
```json
{
  "id": "rec_0001",
  "wav": "rec_0001.wav",
  "sample_rate": 16000,
  "temp_c": 27.5,
  "true_depth_m": 32.4,
  "location": "college tank",
  "noise_condition": "quiet",
  "source": "real",
  "notes": ""
}
```
noise_condition is one of: quiet, traffic, pump, crowd, other. source is real or synthetic. true_depth_m may be null.

### rec_<id>.labels.json (ground truth events)
```json
{"events": [{"type": "splash", "t_s": 2.413}, {"type": "echo", "t_s": 2.607}]}
```
type is splash or echo. Echoes are in time order.

### Event list (detector output)
```json
{"id": "rec_0001", "detector": "threshold",
 "events": [{"type": "splash", "t_s": 2.413, "strength": 0.92},
            {"type": "echo", "t_s": 2.607, "strength": 0.41}]}
```
detector is threshold or ml. strength is 0 to 1.

### Result
```json
{"id": "rec_0001", "detector": "threshold", "depth_m": 33.1,
 "delay_s": 0.1930, "c_mps": 346.6, "confidence": 0.82,
 "echo_count": 3, "method": "echo", "freefall_depth_m": null,
 "flags": []}
```
method is echo, freefall, or fused. flags examples: low_snr, single_echo, no_echo, detectors_disagree.

### Python signatures (package borewell/)
```python
@dataclass
class Event: type: str; t_s: float; strength: float

# io.py
def load_wav(path) -> tuple[np.ndarray, int]
def load_meta(path) -> dict
# preprocess.py
def preprocess(x: np.ndarray, sr: int, band=(100, 7000)) -> np.ndarray   # band-pass + normalize
# detect_threshold.py
def detect_events(x, sr, **cfg) -> list[Event]
# detect_ml.py
def detect_events(x, sr, model_path: str) -> list[Event]
# echo.py
def estimate_delay(x, sr, events) -> tuple[float, int, float]  # delay_s, echo_count, quality 0..1
# depth.py
def speed_of_sound(temp_c: float) -> float
def depth_from_delay(delay_s: float, temp_c: float) -> float
def depth_from_freefall(total_time_s: float, temp_c: float) -> float
# confidence.py
def score(quality, echo_count, snr_db, spacing_error, agreement) -> float  # 0..1
# pipeline.py
def analyze(wav_path, meta_path, detector="threshold") -> dict    # returns Result
# synthetic.py
def make_recording(depth_m, temp_c, snr_db, noise="white", sr=16000, seed=0) -> tuple[np.ndarray, dict]
```

### Stack and style
Python 3.11, numpy, scipy, soundfile, pandas, scikit-learn, streamlit, plotly, pyserial, pytest. Optional: torch for a small CNN. Type hints, short functions, no hidden global state.

### Targets (to validate, not promise)
Median depth error under 3% on test recordings; report the actual numbers per noise condition.

## CHECKPOINT RULE (important)

Your session can be cut off by a usage limit at any time, so never leave progress only in the chat.

After EVERY completed piece of work (a file, function, feature, or decision), end your reply with:

### CHECKPOINT [member-name] #[n]
- Done: what was completed
- Files: paths created or changed
- Decisions: choices others must know (or "none")
- Contract changes: any change to formats, signatures, or physics (or "none")
- Next: the very next step
- Open issues: blockers or questions (or "none")

Rules:
- Output only the NEW checkpoint, under 100 words.
- Never change the contract. Flag needed changes under "Contract changes" and wait for approval.
- If I say "final handoff", stop and give a checkpoint that lets a fresh chat continue with no other context.
- Output code as complete files with the path as a heading. No long explanations.
- If something is unclear, state your assumption in one line and continue.
