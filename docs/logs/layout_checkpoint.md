# Layout and version checkpoint � 2026-11-10

- `scripts/` is already at the repository root with `make_dataset.py` and `recv.py`; `results/scripts/` is absent. No move was needed.
- `firmware/esp32_mic/` contains only `.gitkeep`. No `esp32_mic.ino` source exists in this workspace. Phase A rules prohibit writing firmware.
- `borewell/detect_ml.py` imports only `.Event`; it does not import `borewell.features`. `features.py` and `dataset.py` are absent, and no source copy was found to restore.
- `borewell/synthetic.py` is missing `echo_snr_db`, `no_echo`, and `depth_band` markers and is the older implementation. The claude_sid source was not present in the workspace, so it was not reconstructed or substituted.
- Added `.gitignore` entry `data/synthetic/` and created `docs/logs/`.

Inspection commands:
- `Get-ChildItem scripts -Force`
- `Get-ChildItem results\\scripts -Force -ErrorAction SilentlyContinue`
- `Get-ChildItem -Path . -Filter *.ino -Recurse -File`
- `Select-String -Path borewell\\detect_ml.py -Pattern 'import|def '`
- `Select-String -Path borewell\\synthetic.py -Pattern 'echo_snr_db','no_echo','depth_band'`
- `rg --files -g 'features.py' -g 'dataset.py' -g 'esp32_mic.ino' -g 'synthetic.py'`

## Restore and test checkpoint — 2026-11-10

- Extracted `scripts_fix.zip`: `scripts/make_dataset.py` is 3,368 bytes and `scripts/recv.py` is 7,097 bytes (the archive's latest `recv.py`).
- Updated `pyproject.toml` runtime dependencies to include numpy, scipy, soundfile, pyserial, pytest, pandas, scikit-learn, streamlit, and plotly.
- `python -m pip install soundfile pyserial pytest pandas scikit-learn scipy numpy` succeeded under `C:\Python314\python.exe` (Python 3.14.4). The `pytest` executable on PATH points to a different Anaconda Python 3.12 environment; use `python -m pytest` to test the installed environment.
- `python scripts/make_dataset.py --n 320` succeeded: wrote 320 recordings. Counts: crowd 64, pink 64, pump 64, traffic 64, white 64; depth bands deep 55, mid 144, overlap 53, shallow 68; weak_echo 125, no_echo 36, false_events 97, low_snr 102; echo1_snr_db quantiles [-18.0, -2.6, 13.9].
- `python -m pytest -s tests/`: 3 failed, 37 passed in 55.88s. Failures:
  - `test_pipeline_result_matches_contract`: result contains extra `events` key; `depth_m` is None for this sample.
  - `test_no_echo_gives_none_or_low_confidence[threshold]`: 9/20 handled (45%, required >=90%); 11 false depth estimates had confidence 0.695 to 0.786.
  - `test_gate2_nominal_per_noise_type`: pass fractions crowd 0.55, pink 0.70, pump 0.55, traffic 0.70, white 0.65 (required >=0.90 each). By band: shallow 0.00, overlap 0.52, mid 1.00, deep 1.00. Mean splash SNR 25.0 dB; mean first-echo SNR 17.2 dB.
  - SNR sweep accuracy never reached 90%; best was 65% at 30 dB (median error 0.8%).
- One warning: AnyIO emits `PytestRemovedIn10Warning` for `CallSpec2` alias.
- `docs/CONTRACT.md` remains unchanged per repository instruction not to edit the contract. Requested v1.1 additions and explicit real-data/synthetic-gate target distinction remain pending contract-owner changes.

Commands run:
- `python -m pip install soundfile pyserial pytest pandas scikit-learn scipy numpy`
- `python scripts/make_dataset.py --n 320`
- `python -m pytest -s tests/`

## Recording health guidance — 2026-12-10

- Updated `app/streamlit_app.py` Analyze results to show peak, RMS, and percentage of samples near the clipping limit, with flag-specific guidance for `no_echo` and `low_snr`.
- Verification command: `.\.venv\Scripts\python.exe -m pytest`
- Result: 73 passed, 1 failed in 84.26s. The existing Gate 2 round-trip accuracy test failed: pass fractions were crowd 0.65, pink 0.75, pump 0.70, traffic 0.70, and white 0.70 (target >= 0.90). This change only affects Streamlit rendering.
- Polished the recording health panel with a bordered card, clearer metric labels/help, shorter warning copy, and a clean-state message.
- Syntax check: `.\.venv\Scripts\python.exe -m py_compile app\streamlit_app.py` passed.
- Re-ran `.\.venv\Scripts\python.exe -m pytest`: 73 passed, 1 failed in 92.29s; the same pre-existing Gate 2 round-trip accuracy target failed with the same per-noise pass fractions.

## Theme font sizing — 2026-12-25

- Increased the dashboard's base text, captions, form controls, guide labels, sidebar text, buttons, and metric typography in `app/streamlit_app.py`.
- Verification command: `.\.venv\Scripts\python.exe -m pytest`
- Result: 73 passed, 1 failed in 42.59s. The existing Gate 2 round-trip accuracy test failed; pass fractions were crowd 0.65, pink 0.75, pump 0.70, traffic 0.70, and white 0.70 (target >= 0.90). The theme change only affects Streamlit styling.
