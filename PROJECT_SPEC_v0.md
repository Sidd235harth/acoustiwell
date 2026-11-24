# Acoustic ToA Borewell Water-Level: Project Spec v0

Status: DRAFT v0. Built from the leader chat, the member checkpoints, and the 18-paper list. Not yet reconciled with the synopsis PPT (Group 23) or `01_antigravity_builder_brief.md`, because neither was available when this was written. Where they disagree with this file, tell the leader chat before building.

## 0. How to read this spec

Every non-obvious statement carries a tag:

| Tag | Meaning |
|---|---|
| `[C]` | Contract. Frozen. Change only through the leader chat. |
| `[M]` | Measured on real data. **None exist yet.** |
| `[S]` | Measured on synthetic data only. Do not quote as a real result. |
| `[P#n]` | Taken from paper n in `acoustic_toa_related_papers_18.md`. `[P#1 read]` means the full text was read; all other `[P#n]` come from the list's own summary and must be verified before citing. |
| `[A]` | Assumption or proposal. Replace when evidence arrives. |

## 1. Problem and scope

- **Problem.** A farmer cannot tell the water level in a borewell and wants to check it from a phone.
- **Method.** A stone is dropped into the bore. A dedicated sensor (MEMS mic on an ESP32) records the splash and the echo that follows. Depth = c x dt / 2, where dt is the splash-to-echo gap and c is the speed of sound at the measured temperature.
- **Decision already made.** The phone microphone is dropped; a dedicated sensor is used. Release time is **not** used as t = 0 for the main estimate. Echo timing is primary.
- **Optional cross-check.** Free-fall time plus sound travel time, used only to sanity-check the echo depth `[A]`.
- **Detection.** Two detectors are compared: threshold-based and ML.
- **Output.** A depth, a confidence score, and a Streamlit dashboard showing waveform, events, depth and confidence.
- **Contribution claim.** No peer-reviewed paper was found that combines a dropped stone, splash detection, and echo-gap depth estimation `[P list: "Exact matches: 0"]`. Cite physics texts for the drop formulas, not papers.
- **Non-goals (v0).** Real-time streaming, multi-well fleets, cloud backend, anything that needs a person to lean over the bore.

## 2. Physics (the part every module depends on)

- Speed of sound: `c(T) = 331.3 + 0.606 * T` m/s, T in degrees C. At 20 C this gives 343.42 m/s `[C]`.
- Echo depth: `d = c(T) * dt / 2`. Multi-echo spacing: the k-th echo arrives at `t_splash + k * dt`, so the spacing of several echoes refines dt.
  - A patent in the list averages repeated reflections for the same reason `[P: US7178396B2, list summary]`.
- Sensitivity:
  - 1 ms of delay error is about 17 cm of depth.
  - 10 C of temperature error is about 1.8% of depth. Ignoring temperature entirely at 35 C against a 20 C assumption is about +2.6%, which already breaks a 2% target.
  - One 16 ms analysis frame is about 2.7 m of depth. Frame-level detection can say an echo is present, but depth must come from timing refinement inside the flagged frames.
- Free-fall cross-check: `t_total = sqrt(2d/g) + d/c`, solved for d. This needs the release instant, which the mic does not record. Treat it as weak evidence only `[A]`.
- Temperature: the DS18B20 reads the air at the probe, near the mouth. The air column in the bore may differ. Expect a larger field error than in simulation `[A]`.
- Real-world precedent: a paper on coal-seam gas wells reports maximum errors of 0.34% and 0.50% in a 42.31 m lab setup, using autocorrelation to find the echo and a temperature- and pressure-dependent sound speed `[P#1 read]`. That setup used a gas gun and 10 kHz sampling, so it is a ceiling for what is possible, not a prediction for a stone drop.
- Known difficulties from the literature: multipath in confined wells `[P#2]`, multiple echoes and resonances at low levels `[P#7]`.

## 3. System architecture

```
stone drop -> INMP441 mic -> ESP32 -> USB serial packets -> scripts/recv.py -> WAV + JSON
                 DS18B20 temperature ----^
WAV + JSON -> preprocess -> detector (threshold | ML) -> events -> depth.py -> result -> Streamlit
```

### 3.1 Hardware `[C]`
- ESP32 DevKit (Arduino-ESP32 core 2.0.x, legacy `driver/i2s.h`), INMP441 I2S mic, DS18B20 temperature probe.
- Wiring: INMP441 VDD to 3V3 (never 5 V), GND to GND, L/R to GND, SCK to GPIO26, WS to GPIO25, SD to GPIO22. DS18B20 data to GPIO4 with a 4.7 kOhm pull-up to 3V3. Keep mic wires under 15 cm.
- Mount: PVC tube, mic sealed at one end, open end pointing down at the bore mouth, foam windscreen. Two lengths compared: 10 cm and 25 cm. A closed tube resonates near c/4L (about 860 Hz and 345 Hz), so expect colouring.

### 3.2 Serial packet `[C]`
`0xA5 0x5A | type u8 | len u16 LE | payload`
- type 0: int16 LE audio, 256 samples per packet at 16 kHz, 921600 baud.
- type 1: float32 LE temperature in C. Values of -127 and 85 are rejected.
- The first 500 ms after boot is discarded for mic settling. `recv.py` also discards the first 0.5 s after flushing its input buffer (`--skip`, default 0.5). Whether stale buffered audio really arrives at the start of a recording is **unconfirmed until bring-up** `[A]`.
- There are no packet sequence numbers, so dropped samples are detected only by a wall-time check. Adding a u16 packet counter before Gate 4 is recommended and would be a contract change `[A]`.

### 3.3 Data files `[C]`
- Raw recordings: `data/raw/rec_<id>.wav` + `.json`. Synthetic: `data/synthetic/rec_<id>.wav|.json|.labels.json`. Optional labels directory: `data/labels/`.
- WAV: mono, 16000 Hz, 16-bit PCM, 10 s window.
- Meta JSON keys (exactly): `id, wav, sample_rate, temp_c, true_depth_m, location, noise_condition, source, notes`.
  - `noise_condition` is one of quiet, traffic, pump, crowd, other. `source` is real or synthetic.
  - For real data, `location` is **mandatory** and non-empty. It is the split group, so drops from the same pipe must share it.
- Labels JSON: `{"events": [{"type": "splash"|"echo", "t_s": float, "echo_snr_db": float (echoes only)}]}`, in time order, exactly one splash first.
- Event list (detector output): `{"id", "detector": "threshold"|"ml", "events": [{"type", "t_s", "strength" in 0..1}]}`.
- Result: `{id, detector, depth_m, delay_s, c_mps, confidence in 0..1, echo_count, method: "echo"|"freefall"|"fused", freefall_depth_m, flags: [str]}`. `depth_m` may be `None`.

### 3.4 Code modules (package `borewell/`)

| Module | Purpose | Status |
|---|---|---|
| `synthetic.py` | Seeded synthetic recordings with labels | Written, runs; tests pass except those needing `depth`/`pipeline` |
| `features.py`, `dataset.py` | Frame features, group-split dataset | Written, **untested** |
| `augment.py`, `scripts/train.py` | Noise mixing, RandomForest training | Not written |
| `io.py` (`load_wav`), `preprocess.py` (`preprocess`) | Loading and cleaning | In the main repo; **not seen by the leader chat** |
| `depth.py` | `speed_of_sound`, `depth_from_delay`, `depth_from_freefall` | Expected by tests; **not seen** |
| `pipeline.py` | `analyze(wav_path, json_path, detector) -> result dict` | Expected by tests; **not seen** |
| detectors | Threshold and ML event detection | **Not seen** |
| Streamlit app | Dashboard | Not started |

`preprocess` must return a 1-D array of the same length and sample rate as its input, because `features.prepare()` asserts this to keep frame times aligned with labels.

### 3.5 Contract v1.1 (approved additive changes)
`make_recording_full(...)` returns audio, meta and labels. `make_recording(...)` keeps the v1 signature. New keyword-only arguments: `echo_atten`, `no_echo`, `false_events`. New function `save_recording`. New optional label field `echo_snr_db` on echo events.

## 4. Algorithms

### 4.1 Threshold detector (baseline)
- Onset detection from energy and spectral flux with peak picking, as in the onset-detection tutorial `[P#11]`.
- Per-recording noise-floor normalisation so absolute level does not matter.
- Splash = the strongest onset. Echoes = later onsets consistent with spacing `k * dt`.

### 4.2 Delay estimation
- Splash-to-echo gap from the detected onsets, refined by correlation inside the flagged region.
- Autocorrelation extracts a weak, periodic echo train from intense noise and beat an FFT-filtering baseline in a well-gas setting `[P#1 read]`.
- Generalized cross-correlation with PHAT weighting is the standard prefiltered delay estimator `[P#10]`; use it where the echo is a delayed copy of the splash.
- Shallow bores (about 29 ms gap at 5 m) and the 10 to 35 m band put echoes on the splash tail. Onset picking cannot separate them, so use autocorrelation or cepstrum there `[S]`.

### 4.3 ML detector
- Features per frame (64 ms window, 16 ms hop): 13 MFCC, spectral flux, delta flux, level, all from a floor-subtracted log-mel spectrogram, so constant gain cancels.
- Classes: noise, splash, echo. Labels are onset-only (frame centre within 24 ms of an event). Splash tails count as noise.
- Ambiguous echoes (echo SNR below 0 dB) get label -1 and are ignored in training.
- Baseline model: RandomForest. Use either `class_weight="balanced_subsample"` or negative subsampling, not both. Tune the peak threshold on held-out data, not at 0.5.
- Later option: a small CNN on log-mel `[A]`.
- Training-data ideas from the literature: mix recorded background noise into splash recordings `[P#15]`, per-channel energy normalisation for changing backgrounds `[P#14]`, evaluate across SNR levels `[P#16]`.

### 4.4 Confidence `[A]`
A score in 0..1 built from echo prominence, how many echoes agree on the same spacing, agreement between detectors, and agreement with the free-fall cross-check. For recordings with a splash but no echo, depth must be `None` or confidence at most 0.30 (`LOW_CONF`, an assumption). Check that 0.30 matches the pipeline's real confidence scale.

## 5. Data plan

### 5.1 Synthetic generator
- Seeded and deterministic. 10 s, 16 kHz. Splash plus echoes at `k * 2d/c`, zero-phase filtering so labels stay exact.
- Noise types: white, pink, traffic, pump (50 Hz harmonics), crowd. Temperature varies 15 to 35 C.
- Optional `no_echo` and `false_events` (wall clacks, clicks).
- One amplitude threshold (0.01 relative to the splash) decides what is synthesised and what is labelled.
- Two SNR numbers are reported: `snr_db` over the 0.3 s after splash onset, and `echo1_snr_db` for the first echo. A nominal splash SNR of 20 dB or more gives a first-echo SNR of roughly 10 to 14 dB `[S]`.
- Default dataset: 320 recordings. Median `echo1_snr_db` is about -2.6 dB, so many are deliberately hard `[S]`.
- **Known limitation.** Echo level does **not** depend on depth, only on per-bounce attenuation. A 110 m bore echoes as strongly as a 6 m pipe, which real bores will not. Deep-band results are optimistic until a depth-dependent loss is added `[S]`.

### 5.2 Depth bands (stratify every accuracy result)
shallow below 10 m; overlap 10 to 35 m; mid 35 to 100 m; deep 100 m and above.

### 5.3 Real data protocol
- Order: test pipe, then tank, then open well, then borewell.
- Ground truth first: weighted rope or tape from the mic reference level to the water surface, twice, mean used, note any difference above 5 cm.
- Per drop: start recording, wait about 2.5 s, release the same stone from the same height and spot, stay quiet for the full 10 s, wait about 15 s before the next drop.
- Target: at least 5 depths x 20 drops each. Label noise honestly. Reject and redo on wind gust, clipping warning, dropped-sample warning, or a touched casing.
- Log per depth: date, time, location, tube length, mic offset, tape readings, temperature, weather. Back up `data/raw/` after each session.
- Splits: real data by location (leave-one-location-out, since about 5 depths gives only 1 or 2 test locations at 30%), synthetic by recording id.
- **Report synthetic and real results separately, always.**

### 5.4 Safety (non-negotiable)
Cover secured except at the moment of the drop; nobody leans over or kneels at an open bore; a second person is present with an agreed stop word; children and animals kept away; nothing loose near the opening; stones released at arm's length; check footing; no electrical parts near water; get permission; do not work alone or at night; stop for rain or lightning.

## 6. Gates and pass rules

| Gate | Definition | Status |
|---|---|---|
| 1. Contract frozen | All briefs use contract v1.1; changes go through the leader | v1.1 approved |
| 2. Synthetic round trip | Nominal case (splash SNR 20 to 30 dB, attenuation 0.4 to 0.6, no `no_echo`): at least 90% of recordings within 2% of true depth, **per noise type** | Not claimable: tests have not run against real `depth.py` / `pipeline.py` |
| 3. Hardware recording | ESP32 + mic gives a clean 16 kHz WAV and a temperature value on the PC | Waiting on parts |
| 4. Real data | At least 5 depths x 20 drops, with tape ground truth | Waiting |
| 5. Comparison | `results/compare.csv`: threshold vs ML by noise condition and depth band | Waiting |
| 6. Demo | Streamlit shows waveform, events, depth, confidence end to end | Not started |

Gate 2 also requires: depth `None` or confidence at most `LOW_CONF` on at least 90% of `no_echo` cases; results printed by depth band; both SNR numbers printed.
Gate 2 gaps still to close: a test that ignores temperature at 35 C and should fail the 2% rule; about 50 recordings per noise type instead of 20; one agreed "nominal" attenuation range (tests use 0.4 to 0.6, the dataset script uses 0.3 to 0.6).

Bring-up pass criteria (Gate 3) `[A]`: no WARNING lines; wall time about 10.5 s for a 10 s window plus the 0.5 s skipped head (set the wall-time limit 0.1 to 0.15 s above the measured baseline); mono 16 kHz 16-bit WAV with no clicks or gaps; noise floor about -80 dBFS in a quiet room (investigate above -70, fail above -65); temperature within about 3 C of a reference thermometer; first drop shows a splash and a later echo with peak below 32000.

## 7. Risks

1. **Echo not visible in real recordings.** The whole method depends on it. The Step 0 test with a phone at a well, tank or long pipe (record, look for a splash then a smaller second bump, compare the gap with 2 * depth / 343) is still the biggest unknown `[A]`.
2. Echo timing sensitivity: 1 ms is about 17 cm.
3. Synthetic results look better than real ones (see 5.1 limitation).
4. Temperature gradient and the probe's position (section 2).
5. Multipath, resonances and low-level multiple echoes in narrow or shallow bores `[P#2, P#7]`.
6. Mount resonance colouring the recording (tube length A vs B).
7. Dropped samples near the echo window: 20 ms lost between splash and echo is about a 3.4 m depth error.
8. Hardware delivery delays: keep the synthetic path moving.
9. Tool limits: usage limits on member accounts and the Antigravity crash. Mitigate with short briefs, checkpoints, and commits.

## 8. Literature map

No exact match was found. Use these for what they support. Items marked P in the source list still need authors, year and DOI confirmed before citing.

| # | Source | Used for | Status |
|---|---|---|---|
| 1 | Zhang, Fan, Wu, Liu, *Energies* 10(12) 1961, 2017 (autocorrelation, CSG wells) | Weak echo in noise; ACF vs FFT; temperature/pressure-dependent c | Read |
| 2 | *Sensors* 26(12) 3672, 2026 (dual-signal ToF) | Multipath limitations; limitations section | List only |
| 3 | *Energies* 11(12) 3454, 2018 (tubing leakage) | Error sources in travel time and velocity | List only |
| 4 | McCoy, Becker, Podio (Echometer) | Digital acquisition, cross-correlation, shallow levels | List only |
| 5 | Nolen, Gibbs | On-site speed-of-sound calibration | List only |
| 6 | Acoustic groundwater level monitoring system (ResearchGate) | Deployable sensor design, remote link | List only |
| 7 | *IEEE TUFFC* 2024, DOI 10.1109/tuffc.2024.3525407 | Low-level multiple echoes and resonances | List only |
| 8 | *Appl. Sci.* 14(6) 2632, 2024 | Audio timing accuracy for free-fall | List only |
| 9 | Hellesund, *Phys. Educ.* 54(3), 2019 | Speed of sound in a tube; on-site c | List only |
| 10 | Knapp and Carter, *IEEE TASSP* 24(4), 1976 | GCC / GCC-PHAT delay estimation | List only |
| 11 | Bello et al., *IEEE TSAP* 13(5), 2005 | Onset detection for the threshold baseline | List only |
| 12 | McLoughlin et al., *PLOS ONE* 2017 | Threshold vs ML under noise | List only |
| 13 to 18 | Sound-event-detection papers (active learning, bioacoustics, soundscape synthesis, SNR evaluation, domain adaptation, semi-supervised) | Rare events, noise robustness, augmentation, accuracy-vs-SNR plots | List only |
| Extra | US7178396B2 patent; Hackaday hammer-and-phone well measurement (2024, about 3% reported, informal) | Multi-echo averaging; informal precedent | List only |

Gaps to state in the survey: no stone-splash plus echo plus ML study found; free-fall plus sound travel is textbook physics.

## 9. Ownership

| Owner | Area |
|---|---|
| claude_gming | Hardware, firmware, `recv.py`, bring-up, field protocol, mount, safety |
| claude_mster_mind | Features, dataset, augmentation, training, ML detector |
| claude_sid | Synthetic generator, dataset script, tests |
| claude_clg | Literature, citations, report writing |
| Antigravity / Codex | Builder for the main repo (`depth`, `pipeline`, detectors, app); **exact split not confirmed** |
| Human router (Siddharth) | Moves briefs and checkpoints between chats, runs code in the real repo, field work, commits |
| This leader chat | Contract, gate reviews, spec |

## 10. Open decisions

1. Step 0 result: is the echo visible, and what is the measured gap?
2. Real accuracy target. 2% is the current Gate 2 number `[A]`; confirm it with the guide.
3. Depth range to support in the field, so the depth bands and deep-band loss model match reality.
4. Who owns `depth.py`, `pipeline.py` and the detectors, and where the current code lives.
5. Whether to add a packet counter to the serial format before Gate 4.
6. Reconcile this spec with the synopsis and the Antigravity brief.

## 11. Change log
- v0: first draft from checkpoints and the paper list.
