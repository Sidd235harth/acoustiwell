"""Unit tests for ESP32 Wi-Fi AP HTTP stream client, reconnect recovery, and dashboard UI."""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from borewell.live_serial import HDR, SR, T_AUDIO, T_TEMP
from borewell.live_wifi import LiveWiFiStream, parse_stream_url, probe_wifi_status
from borewell.synthetic import make_recording


def _encode_packet(ptype: int, payload: bytes) -> bytes:
    return HDR + bytes([ptype]) + struct.pack("<H", len(payload)) + payload


class _FakeSocket:
    """In-memory TCP socket stub simulating an ESP32 HTTP server response."""

    def __init__(self, stream_bytes: bytes, chunk_size: int = 2048, eof_stops: bool = True) -> None:
        self._data = stream_bytes
        self._pos = 0
        self._chunk = chunk_size
        self._eof_stops = eof_stops
        self.sent = bytearray()
        self.closed = False

    def setsockopt(self, *_args) -> None:
        pass

    def settimeout(self, _timeout: float) -> None:
        pass

    def sendall(self, data: bytes) -> None:
        self.sent.extend(data)

    def recv(self, n: int) -> bytes:
        if self.closed:
            return b""
        if self._pos >= len(self._data):
            if self._eof_stops:
                return b""
            time.sleep(0.01)
            return b""
        end = min(len(self._data), self._pos + min(self._chunk, max(1, n)))
        out = self._data[self._pos:end]
        self._pos = end
        return out

    def shutdown(self, _how: int) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_parse_stream_url_variants():
    assert parse_stream_url("http://192.168.4.1/stream") == ("192.168.4.1", 80, "/stream")
    assert parse_stream_url("192.168.4.1:8080") == ("192.168.4.1", 8080, "/stream")
    with pytest.raises(ValueError):
        parse_stream_url("ws://192.168.4.1/stream")


def test_probe_wifi_status_parses_json():
    body = b'{"status":"ok","device":"acoustiwell-esp32","sample_rate":16000,"temp_c":26.4}'
    raw = (
        f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode("ascii")
        + body
    )
    fake = _FakeSocket(raw, chunk_size=64, eof_stops=True)
    status = probe_wifi_status("http://192.168.4.1/stream", socket_factory=lambda *a, **kw: fake)
    assert status["status"] == "ok"
    assert status["temp_c"] == 26.4
    assert b"GET /status HTTP/1.1" in bytes(fake.sent)
    assert fake.closed


def test_wifi_stream_skip_buffer_and_capture():
    skip_samples = int(0.5 * SR)
    keep_samples = int(1.0 * SR)
    head = np.full(skip_samples, 7777, dtype="<i2")
    body = (np.arange(keep_samples, dtype=np.int64) % 4000).astype("<i2")
    all_samples = np.concatenate([head, body])

    payload = bytearray(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\r\n")
    payload.extend(_encode_packet(T_TEMP, struct.pack("<f", 26.75)))
    for i in range(0, all_samples.size, 256):
        payload.extend(_encode_packet(T_AUDIO, all_samples[i:i + 256].tobytes()))

    fake = _FakeSocket(bytes(payload), chunk_size=4096, eof_stops=False)
    stream = LiveWiFiStream(
        "http://192.168.4.1/stream",
        buffer_s=2.0,
        skip_s=0.5,
        auto_reconnect=False,
        socket_factory=lambda *a, **kw: fake,
    )

    with stream:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = stream.snapshot(preview_s=1.0)
            if snap.buffered_s >= 1.0 and snap.temp_c is not None:
                break
            time.sleep(0.02)

        snap = stream.snapshot(preview_s=1.0)
        assert snap.connected
        assert snap.transport == "wifi"
        assert np.isclose(snap.temp_c, 26.75)
        tail = stream.snapshot_last(1.0)
        assert tail is not None and np.array_equal(tail, body)

    assert b"GET /stream HTTP/1.1" in bytes(fake.sent)
    assert fake.closed


def test_wifi_stream_auto_reconnects_after_drop():
    s1_samples = np.full(256 * 10, 1000, dtype="<i2")
    s2_samples = np.full(256 * 10, 2000, dtype="<i2")

    pkt1 = b"HTTP/1.1 200 OK\r\n\r\n" + _encode_packet(T_TEMP, struct.pack("<f", 25.0)) + b"".join(
        _encode_packet(T_AUDIO, s1_samples[i:i + 256].tobytes()) for i in range(0, s1_samples.size, 256)
    )
    pkt2 = b"HTTP/1.1 200 OK\r\n\r\n" + _encode_packet(T_TEMP, struct.pack("<f", 26.0)) + b"".join(
        _encode_packet(T_AUDIO, s2_samples[i:i + 256].tobytes()) for i in range(0, s2_samples.size, 256)
    )

    sockets = [
        _FakeSocket(pkt1, chunk_size=2048, eof_stops=True),   # drops immediately after pkt1
        _FakeSocket(pkt2, chunk_size=2048, eof_stops=False),  # stays connected after reconnect
    ]
    idx = {"n": 0}

    def factory(*_args, **_kwargs):
        sock = sockets[min(idx["n"], len(sockets) - 1)]
        idx["n"] += 1
        return sock

    stream = LiveWiFiStream(
        "http://192.168.4.1/stream",
        skip_s=0.0,
        auto_reconnect=True,
        reconnect_delay_s=0.05,
        socket_factory=factory,
    )
    with stream:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = stream.snapshot()
            if snap.total_samples >= s1_samples.size + s2_samples.size and snap.temp_c == 26.0:
                break
            time.sleep(0.02)

        snap = stream.snapshot()
        assert snap.total_samples >= s1_samples.size + s2_samples.size
        assert snap.temp_c == 26.0
        assert not snap.reconnecting
        assert snap.error is None


def test_streamlit_wifi_mode_connect_snapshot_and_no_temp_honesty(monkeypatch, tmp_path: Path):
    import borewell.live_serial as serial_mod
    import borewell.live_wifi as wifi_mod

    audio, _ = make_recording(40, 20, 25, seed=14)
    pcm = np.round(np.clip(audio, -1, 1) * 32767).astype("<i2")
    raw = bytearray(b"HTTP/1.1 200 OK\r\n\r\n")
    # Intentionally omit temp packet to verify dashboard does not fabricate a reading
    for i in range(0, pcm.size, 256):
        raw.extend(_encode_packet(T_AUDIO, pcm[i:i + 256].tobytes()))

    fake = _FakeSocket(bytes(raw), chunk_size=65536, eof_stops=False)
    real_save = serial_mod.save_recording_pair
    monkeypatch.setattr(
        wifi_mod,
        "LiveWiFiStream",
        lambda url, auto_reconnect=True: LiveWiFiStream(
            url, buffer_s=12.0, skip_s=0.0, auto_reconnect=auto_reconnect, socket_factory=lambda *a, **kw: fake
        ),
    )
    monkeypatch.setattr(
        serial_mod,
        "save_recording_pair",
        lambda _out_dir, *args, **kwargs: real_save(tmp_path, *args, **kwargs),
    )

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    # Wi-Fi (Wireless) is default
    connect_btn = next(b for b in at.button if b.key == "connect_wifi_esp32")
    connect_btn.click().run()
    assert not at.exception

    deadline = time.monotonic() + 3.0
    stream = at.session_state["live_stream"]
    while time.monotonic() < deadline and stream.snapshot().buffered_s < 10.0:
        time.sleep(0.02)

    at.run()
    assert not at.exception
    temp_metric = next(m for m in at.metric if m.label == "Live temperature")
    assert temp_metric.value == "Waiting…"

    snap_btn = next(b for b in at.button if b.key == "snapshot_live_buffer")
    snap_btn.click().run()
    assert not at.exception

    meta = json.loads((tmp_path / "rec_0001.json").read_text(encoding="utf-8"))
    assert meta["temp_c"] is None
    assert "transport=wifi" in meta["notes"]
    assert "no_temp" in at.session_state["live_analysis_payload"]["result"]["flags"]

    disc_btn = next(b for b in at.button if b.key == "disconnect_esp32")
    disc_btn.click().run()
    assert not at.exception
    assert fake.closed
