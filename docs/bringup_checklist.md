# Bring-up checklist (day the parts arrive)

Wire per `docs/wiring.md`, flash with `SELFTEST_SINE 0`.

1. **Clean 16 kHz WAV on the PC.** `python scripts/recv.py --list-ports`, then record one clip while talking and clapping. Pass: no WARNING lines, wall time about 10.5 s (10 s window plus 0.5 s discarded head), Audacity shows mono 16000 Hz 16-bit, speech is clear, no clicks or gaps. Fail hints: silence means L/R or SD wiring; hiss or clicks mean long wires or 5 V on VDD.
2. **Buffer-flush test** (a guess about stale buffered data, to be confirmed). Run `python scripts/recv.py --port <PORT> --skip 0`, sit at the depth prompt for 30 s, then record. Open the WAV and look at the first 0.5 s for a click or a jump. Click present: the default `--skip 0.5` is needed, keep it; if a click is still there with the default, raise `--skip`. Clean: leave the default anyway, it costs nothing because the drop happens at about 2.5 s.
3. **Noise floor in a quiet room.** `python scripts/recv.py --port <PORT> --check`. Expect about -80 dBFS. Above -70: investigate (power bank noise, wire length, grounding). Above -65: fail. (-65 is a lenient limit, not the expected value.)
4. **Temperature appears.** `--check` prints a temp within about 3 C of a reference thermometer and rises when the probe is held in a hand. NONE: check the 4.7 kOhm pull-up and GPIO4.
5. **First drop test.** Drop a stone into a pipe or tank with known depth, record, open the WAV. Pass: splash visible, a later echo visible, peak below 32000 (no clipping). Rough sanity only: depth about c x dt / 2 with dt read off the waveform, compared with the tape value. No detection code yet.
