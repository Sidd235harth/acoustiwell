#!/usr/bin/env python3
"""PC receiver for the ESP32 borewell mic. Writes data/raw/rec_<id>.wav + .json (contract v1).

Usage:  python scripts/recv.py --port COM5            (record loop)
        python scripts/recv.py --port COM5 --check    (3 s level + temperature check, no save)
        python scripts/recv.py --port COM5 --skip 0   (keep the stale head, for the buffer test)
        python scripts/recv.py --list-ports
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import serial
from serial.tools import list_ports
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from borewell.live_serial import (  # noqa: E402
    DEFAULT_BAUD,
    DEFAULT_SKIP_S,
    HDR,
    MAX_PAYLOAD,
    NOISE_CONDITIONS as NOISE,
    PacketParser,
    SR,
    T_AUDIO,
    T_TEMP,
    level_stats,
    next_recording_id as next_id,
)


def record(ser: serial.Serial, seconds: float, skip_s: float = DEFAULT_SKIP_S
           ) -> tuple[np.ndarray, float | None, float]:
    """Collect skip_s + seconds of audio, drop the first skip_s.

    Returns (int16 samples of length seconds*SR, latest temp_c, elapsed wall s).
    """
    parser = PacketParser()
    ser.reset_input_buffer()
    skip, need = int(skip_s * SR), int(seconds * SR)
    chunks: list[np.ndarray] = []
    got, temp = 0, None
    t0 = time.monotonic()
    while got < skip + need:
        if time.monotonic() - t0 > (seconds + skip_s) * 3 + 5:
            raise TimeoutError("no audio from ESP32 (check port, baud, wiring)")
        for ptype, payload in parser.feed(ser.read(ser.in_waiting or 1)):
            if ptype == T_AUDIO:
                a = np.frombuffer(payload, dtype="<i2")
                chunks.append(a)
                got += a.size
            else:
                temp = float(np.frombuffer(payload, dtype="<f4")[0])
    audio = np.concatenate(chunks)[skip:skip + need].astype(np.int16)
    return audio, temp, time.monotonic() - t0


def report(audio: np.ndarray, temp: float | None, elapsed: float, expected_s: float) -> None:
    """expected_s = seconds of audio captured on the wire (window + skipped head)."""
    db, peak = level_stats(audio)
    print(f"RMS {db:.1f} dBFS | peak {peak}/32767 | temp {temp if temp is not None else 'NONE'} C "
          f"| wall {elapsed:.2f} s for {expected_s:.1f} s captured")
    if peak >= 32000:
        print("WARNING: clipping")
    if elapsed > expected_s * 1.1 + 0.5:
        print("WARNING: wall time too long, samples were probably dropped")
    if temp is None:
        print("WARNING: no temperature packet received")


def ask_depth() -> float | None | str:
    while True:
        s = input("True depth in m (blank = unknown, q = quit): ").strip().lower()
        if s == "q":
            return "q"
        if s == "":
            return None
        try:
            return float(s)
        except ValueError:
            print("Enter a number.")


def ask_noise(default: str) -> str:
    while True:
        s = input(f"Noise condition {NOISE} [{default}]: ").strip().lower() or default
        if s in NOISE:
            return s
        print("Pick one of the listed values.")


def save(out: Path, audio: np.ndarray, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sf.write(out / meta["wav"], audio, SR, subtype="PCM_16")
    (out / f"{meta['id']}.json").write_text(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--skip", type=float, default=DEFAULT_SKIP_S,
                    help="seconds of stale head to discard (0 for the buffer test)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list-ports", action="store_true")
    args = ap.parse_args()

    if args.list_ports:
        for p in list_ports.comports():
            print(p.device, p.description)
        return
    if not args.port:
        ap.error("--port is required")

    with serial.Serial(args.port, args.baud, timeout=0.1) as ser:
        time.sleep(1.0)  # let the ESP32 finish boot and the 500 ms mic settling
        if args.check:
            audio, temp, el = record(ser, 3.0, args.skip)
            report(audio, temp, el, 3.0 + args.skip)
            return
        out = Path(args.out)
        location, noise = "", "quiet"
        while True:
            depth = ask_depth()
            if depth == "q":
                break
            loc = input(f"Location [{location}]: ").strip() or location
            while not loc:
                loc = input("Location (site/pipe name, required): ").strip()
            location = loc
            noise = ask_noise(noise)
            notes = input("Notes (optional): ").strip()
            input(f"Press Enter to start the {args.seconds:.0f} s recording, "
                  "then drop the stone after about 2.5 s...")
            print("RECORDING...")
            audio, temp, el = record(ser, args.seconds, args.skip)
            rid = next_id(out)
            meta = {"id": rid, "wav": f"{rid}.wav", "sample_rate": SR,
                    "temp_c": temp, "true_depth_m": depth, "location": location,
                    "noise_condition": noise, "source": "real", "notes": notes}
            save(out, audio, meta)
            print(f"Saved {rid}")
            report(audio, temp, el, args.seconds + args.skip)


if __name__ == "__main__":
    main()
