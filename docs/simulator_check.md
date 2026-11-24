# Simulator check

Purpose: verify firmware logic before parts arrive. Simulators do **not** model real acoustics, mic noise, DMA timing or USB throughput, so this proves logic only.

1. **Simulator** (OpenHW Studio or Cirkit Designer): ESP32 + INMP441 wired per `docs/wiring.md`; set the mic part to a 1 kHz sine (then white noise). Confirm it builds with the libraries and that the serial output starts with `A5 5A 00 00 02` (type 0, length 512 = 0x0200).
2. **Self-test mode** (works on a bare ESP32, no mic): set `SELFTEST_SINE 1`, flash, run `python scripts/recv.py --port <PORT> --check`.
   Expected: RMS about -15.3 dBFS, peak about 8000, no WARNING lines. Temperature shows NONE unless the DS18B20 is attached.
3. Run a full `recv.py` record in self-test mode; open the WAV in Audacity: mono, 16000 Hz, 16-bit, clean 1 kHz tone, no gaps.
4. Set `SELFTEST_SINE 0` before real use.
