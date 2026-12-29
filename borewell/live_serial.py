"""Live ESP32 USB-serial packet parsing, rolling audio buffer, and recording helpers."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

import numpy as np
import serial
from serial.tools import list_ports
import soundfile as sf

SR = 16000
HDR = b"\xa5\x5a"
T_AUDIO = 0
T_TEMP = 1
MAX_PAYLOAD = 4096
NOISE_CONDITIONS = ("quiet", "traffic", "pump", "crowd", "other")
DEFAULT_SKIP_S = 0.5
DEFAULT_BAUD = 921600


class PacketParser:
    """Incremental parser with resync on the 0xA5 0x5A header."""

    def __init__(self) -> None:
        self.buf = bytearray()

    @staticmethod
    def _valid(ptype: int, n: int) -> bool:
        if ptype == T_AUDIO:
            return 0 < n <= MAX_PAYLOAD and n % 2 == 0
        return ptype == T_TEMP and n == 4

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self.buf.extend(data)
        out: list[tuple[int, bytes]] = []
        while True:
            i = self.buf.find(HDR)
            if i < 0:
                del self.buf[:-1]  # keep a possible lone 0xA5
                break
            if i > 0:
                del self.buf[:i]
            if len(self.buf) < 5:
                break
            ptype, n = self.buf[2], self.buf[3] | (self.buf[4] << 8)
            if not self._valid(ptype, n):
                del self.buf[:1]  # false header, resync
                continue
            if len(self.buf) < 5 + n:
                break
            out.append((ptype, bytes(self.buf[5:5 + n])))
            del self.buf[:5 + n]
        return out


@dataclass(frozen=True)
class LiveSnapshot:
    """Thread-safe snapshot of the current live ESP32 audio/temperature stream."""

    connected: bool
    port: str
    temp_c: float | None
    temp_age_s: float | None
    rms_dbfs: float
    peak: int
    buffered_s: float
    total_samples: int
    sample_rate_hz: float
    preview_audio: np.ndarray
    capture_active: bool
    capture_progress_s: float
    capture_target_s: float
    error: str | None
    reconnecting: bool = False
    transport: str = "serial"
    capture_manual: bool = False


def list_serial_ports() -> list[tuple[str, str]]:
    """Return available serial ports as (device, description) tuples."""
    return [(port.device, port.description) for port in list_ports.comports()]


def level_stats(audio: np.ndarray) -> tuple[float, int]:
    """Compute RMS level (dBFS) and max absolute sample for int16 PCM audio."""
    if audio.size == 0:
        return -180.0, 0
    x = audio.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(x ** 2)))
    return 20.0 * float(np.log10(max(rms, 1e-9))), int(np.max(np.abs(audio.astype(np.int32))))


def next_recording_id(out_dir: str | Path) -> str:
    """Return the next sequential rec_XXXX identifier in out_dir."""
    out = Path(out_dir)
    if not out.exists():
        return "rec_0001"
    nums = [
        int(m.group(1))
        for p in out.glob("rec_*.wav")
        if (m := re.fullmatch(r"rec_(\d+)\.wav", p.name))
    ]
    return f"rec_{max(nums, default=0) + 1:04d}"


def build_raw_meta(
    rec_id: str,
    temp_c: float | None,
    true_depth_m: float | None,
    location: str,
    noise_condition: str,
    notes: str = "",
) -> dict[str, Any]:
    """Build contract-v1 metadata for a real ESP32 recording."""
    if noise_condition not in NOISE_CONDITIONS:
        raise ValueError(f"Invalid noise_condition: {noise_condition}")
    return {
        "id": rec_id,
        "wav": f"{rec_id}.wav",
        "sample_rate": SR,
        "temp_c": None if temp_c is None else round(float(temp_c), 2),
        "true_depth_m": None if true_depth_m is None else float(true_depth_m),
        "location": location.strip(),
        "noise_condition": noise_condition,
        "source": "real",
        "notes": notes.strip(),
    }


def save_recording_pair(
    out_dir: str | Path,
    audio_int16: np.ndarray,
    temp_c: float | None,
    true_depth_m: float | None,
    location: str,
    noise_condition: str,
    notes: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Save a mono 16 kHz PCM WAV and contract metadata JSON in out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rec_id = next_recording_id(out)
    meta = build_raw_meta(rec_id, temp_c, true_depth_m, location, noise_condition, notes)
    if extra_meta:
        meta.update(extra_meta)
    wav_path = out / meta["wav"]
    meta_path = out / f"{rec_id}.json"
    sf.write(wav_path, np.asarray(audio_int16, dtype=np.int16), SR, subtype="PCM_16")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return wav_path, meta_path, meta


class BasePacketStream:
    """Thread-safe rolling buffer, capture controller, and telemetry for 0xA5 0x5A packet streams."""

    def __init__(
        self,
        endpoint: str,
        transport: str,
        buffer_s: float = 15.0,
        skip_s: float = DEFAULT_SKIP_S,
    ) -> None:
        self.port = endpoint
        self.transport = transport
        self._max_samples = max(SR, int(round(buffer_s * SR)))
        self._skip_remaining = max(0, int(round(skip_s * SR)))

        self._lock = threading.Lock()
        self._parser = PacketParser()
        self._chunks: deque[np.ndarray] = deque()
        self._buffered_samples = 0
        self._total_samples = 0
        self._rate_window: deque[tuple[float, int]] = deque()

        self._temp_c: float | None = None
        self._temp_at: float | None = None
        self._error: str | None = None
        self._reconnecting = False

        self._capture_chunks: list[np.ndarray] = []
        self._capture_target = 0
        self._capture_got = 0
        self._capture_manual = False
        self._capture_max_samples = 0
        self._capture_release_sample: int | None = None

        self._running = False
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def start(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> BasePacketStream:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def start_capture(self, duration_s: float | None = None, max_manual_s: float = 300.0) -> None:
        """Begin capturing incoming packets (open-ended when duration_s is None)."""
        if duration_s is not None and duration_s <= 0:
            raise ValueError("duration_s must be positive")
        with self._lock:
            self._capture_chunks = []
            self._capture_got = 0
            self._capture_release_sample = None
            if duration_s is None:
                self._capture_manual = True
                self._capture_target = 0
                self._capture_max_samples = max(SR, int(round(max_manual_s * SR)))
            else:
                self._capture_manual = False
                self._capture_target = int(round(duration_s * SR))
                self._capture_max_samples = self._capture_target

    def mark_release(self) -> float | None:
        """Record the exact captured sample index when the stone is released."""
        with self._lock:
            if not (self._capture_manual or self._capture_target > 0):
                return None
            self._capture_release_sample = self._capture_got
            return self._capture_release_sample / SR

    def release_time_s(self) -> float | None:
        """Return the marked stone-release offset in seconds within the current capture."""
        with self._lock:
            if self._capture_release_sample is None:
                return None
            return self._capture_release_sample / SR

    def capture_snapshot(self) -> tuple[np.ndarray, int | None]:
        """Return a copy of the currently captured audio and marked release sample index."""
        with self._lock:
            audio = (
                np.concatenate(self._capture_chunks).astype(np.int16)
                if self._capture_chunks
                else np.empty(0, dtype=np.int16)
            )
            return audio, self._capture_release_sample

    def cancel_capture(self) -> None:
        """Abort any active fixed-duration or manual capture."""
        with self._lock:
            self._capture_chunks = []
            self._capture_target = 0
            self._capture_got = 0
            self._capture_manual = False
            self._capture_max_samples = 0
            self._capture_release_sample = None

    def stop_capture(self) -> np.ndarray:
        """Stop an active manual/fixed capture and return all collected int16 samples."""
        with self._lock:
            audio = (
                np.concatenate(self._capture_chunks).astype(np.int16)
                if self._capture_chunks
                else np.empty(0, dtype=np.int16)
            )
            self._capture_chunks = []
            self._capture_target = 0
            self._capture_got = 0
            self._capture_manual = False
            self._capture_max_samples = 0
            self._capture_release_sample = None
            return audio

    def take_capture(self) -> np.ndarray | None:
        """Return captured int16 audio once a fixed-duration target is reached, else None."""
        with self._lock:
            if self._capture_manual or self._capture_target <= 0 or self._capture_got < self._capture_target:
                return None
            audio = np.concatenate(self._capture_chunks)[: self._capture_target].astype(np.int16)
            self._capture_chunks = []
            self._capture_target = 0
            self._capture_got = 0
            self._capture_max_samples = 0
            self._capture_release_sample = None
            return audio

    def snapshot_last(self, duration_s: float = 10.0) -> np.ndarray | None:
        """Return the latest duration_s of buffered int16 audio, or None if not enough yet."""
        need = int(round(duration_s * SR))
        with self._lock:
            if self._buffered_samples < need or not self._chunks:
                return None
            return np.concatenate(list(self._chunks))[-need:].astype(np.int16)

    def _tail_int16(self, max_samples: int) -> np.ndarray:
        """Read up to max_samples from the tail of _chunks. Caller must hold _lock."""
        if not self._chunks or max_samples <= 0:
            return np.empty(0, dtype=np.int16)
        needed = min(max_samples, self._buffered_samples)
        collected: list[np.ndarray] = []
        remaining = needed
        for chunk in reversed(self._chunks):
            if remaining <= 0:
                break
            if chunk.size <= remaining:
                collected.append(chunk)
                remaining -= chunk.size
            else:
                collected.append(chunk[-remaining:])
                remaining = 0
        collected.reverse()
        return np.concatenate(collected) if len(collected) > 1 else collected[0].copy()

    def snapshot(self, preview_s: float = 4.0, meter_s: float = 0.5) -> LiveSnapshot:
        """Return a consistent snapshot of live audio, temperature, and capture progress."""
        now = time.monotonic()
        with self._lock:
            preview_i16 = self._tail_int16(int(round(preview_s * SR)))
            meter_i16 = preview_i16[-int(round(meter_s * SR)):] if preview_i16.size else preview_i16
            rms_dbfs, peak = level_stats(meter_i16)
            cutoff = now - 2.0
            while self._rate_window and self._rate_window[0][0] < cutoff:
                self._rate_window.popleft()
            if len(self._rate_window) >= 2:
                span = max(self._rate_window[-1][0] - self._rate_window[0][0], 1e-3)
                rate = sum(count for _, count in list(self._rate_window)[1:]) / span
            else:
                rate = 0.0
            temp_age = None if self._temp_at is None else max(0.0, now - self._temp_at)
            return LiveSnapshot(
                connected=self._running,
                port=self.port,
                temp_c=self._temp_c,
                temp_age_s=temp_age,
                rms_dbfs=rms_dbfs,
                peak=peak,
                buffered_s=self._buffered_samples / SR,
                total_samples=self._total_samples,
                sample_rate_hz=rate,
                preview_audio=(preview_i16.astype(np.float32) / 32768.0),
                capture_active=self._capture_manual or self._capture_target > 0,
                capture_progress_s=self._capture_got / SR,
                capture_target_s=0.0 if self._capture_manual else self._capture_target / SR,
                error=self._error,
                reconnecting=self._reconnecting,
                transport=self.transport,
                capture_manual=self._capture_manual,
            )

    def _feed_bytes(self, data: bytes, now: float) -> None:
        for ptype, payload in self._parser.feed(data):
            self._ingest_packet(ptype, payload, now)

    def _ingest_packet(self, ptype: int, payload: bytes, now: float) -> None:
        if ptype == T_TEMP:
            temp = float(np.frombuffer(payload, dtype="<f4")[0])
            with self._lock:
                self._temp_c = temp
                self._temp_at = now
            return

        samples = np.frombuffer(payload, dtype="<i2").copy()
        if self._skip_remaining > 0:
            drop = min(self._skip_remaining, samples.size)
            self._skip_remaining -= drop
            samples = samples[drop:]
        if samples.size == 0:
            return

        with self._lock:
            self._chunks.append(samples)
            self._buffered_samples += samples.size
            self._total_samples += samples.size
            self._rate_window.append((now, samples.size))
            while self._buffered_samples - self._chunks[0].size >= self._max_samples:
                removed = self._chunks.popleft()
                self._buffered_samples -= removed.size
            if (self._capture_manual or self._capture_target > 0) and self._capture_got < self._capture_max_samples:
                need = self._capture_max_samples - self._capture_got
                piece = samples[:need]
                self._capture_chunks.append(piece)
                self._capture_got += piece.size


class LiveSerialStream(BasePacketStream):
    """Background serial reader for live ESP32 audio + temperature monitoring and capture."""

    def __init__(
        self,
        port: str,
        baud: int = DEFAULT_BAUD,
        buffer_s: float = 15.0,
        skip_s: float = DEFAULT_SKIP_S,
        serial_factory: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(endpoint=port, transport="serial", buffer_s=buffer_s, skip_s=skip_s)
        self.baud = baud
        self._serial_factory = serial_factory or serial.Serial
        self._ser: Any | None = None

    def start(self) -> None:
        """Open the serial port and begin streaming packets in a background thread."""
        with self._lock:
            if self._running:
                return
            self._error = None
        ser = self._serial_factory(self.port, self.baud, timeout=0.05)
        if hasattr(ser, "reset_input_buffer"):
            ser.reset_input_buffer()
        with self._lock:
            self._ser = ser
            self._running = True
        self._thread = threading.Thread(target=self._read_loop, name=f"esp32-{self.port}", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop the reader thread and close the serial port."""
        with self._lock:
            self._running = False
            ser = self._ser
            self._ser = None
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass

    def _read_loop(self) -> None:
        try:
            while True:
                with self._lock:
                    if not self._running or self._ser is None:
                        break
                    ser = self._ser
                waiting = getattr(ser, "in_waiting", 0)
                data = ser.read(waiting or 1)
                if not data:
                    continue
                self._feed_bytes(data, time.monotonic())
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
        finally:
            with self._lock:
                self._running = False
                ser = self._ser
                self._ser = None
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
