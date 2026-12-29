"""Tests for unlimited Start/Stop live recording and 3-4 drop multi-test confidence."""
from __future__ import annotations

import struct
import time
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from borewell.live_serial import HDR, LiveSerialStream, SR, T_AUDIO, T_TEMP
from borewell.multi_test import aggregate_trials, split_drop_segments
from borewell.pipeline import analyze_detailed
from borewell.synthetic import make_recording_full


def _encode_packet(ptype: int, payload: bytes) -> bytes:
    return HDR + bytes([ptype]) + struct.pack("<H", len(payload)) + payload


class _ChunkedSerial:
    """In-memory serial stub for open-ended Start/Stop capture tests."""

    def __init__(self, data: bytes, chunk_size: int = 32768) -> None:
        self._data = data
        self._pos = 0
        self._chunk = chunk_size
        self.closed = False

    @property
    def in_waiting(self) -> int:
        return min(self._chunk, max(0, len(self._data) - self._pos))

    def reset_input_buffer(self) -> None:
        pass

    def read(self, n: int = 1) -> bytes:
        if self.closed:
            return b""
        if self._pos >= len(self._data):
            time.sleep(0.01)
            return b""
        end = min(len(self._data), self._pos + max(1, n))
        out = self._data[self._pos:end]
        self._pos = end
        return out

    def close(self) -> None:
        self.closed = True


def test_manual_start_stop_capture_exceeds_ten_seconds():
    # Feed 13 s of audio without any 10 s ceiling
    total_s = 13.0
    samples = (np.arange(int(total_s * SR), dtype=np.int64) % 3000).astype("<i2")
    raw = bytearray(_encode_packet(T_TEMP, struct.pack("<f", 26.0)))
    for i in range(0, samples.size, 256):
        raw.extend(_encode_packet(T_AUDIO, samples[i:i + 256].tobytes()))

    fake = _ChunkedSerial(bytes(raw), chunk_size=65536)
    stream = LiveSerialStream("COM_MANUAL", buffer_s=4.0, skip_s=0.0, serial_factory=lambda *a, **kw: fake)
    stream.start_capture(None)
    with stream:
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and stream.snapshot().capture_progress_s < total_s:
            time.sleep(0.02)

        snap = stream.snapshot()
        assert snap.capture_active
        assert snap.capture_manual
        assert snap.capture_progress_s >= total_s
        assert stream.take_capture() is None  # never auto-stops on manual mode

        recorded = stream.stop_capture()
        assert recorded.size == samples.size
        assert np.array_equal(recorded, samples)
        assert not stream.snapshot().capture_active


def test_split_drop_segments_handles_single_and_multi_drop():
    single, _, _ = make_recording_full(40.0, 25.0, 25.0, "white", sr=SR, seed=21)
    assert len(split_drop_segments(single, SR)) == 1

    # Build an 18 s recording containing 3 distinct 40 m drops spaced 5 s apart
    parts = []
    for seed in (101, 102, 103):
        seg, _, _ = make_recording_full(40.0, 25.0, 25.0, "white", sr=SR, seed=seed)
        parts.append(seg[: 6 * SR])
    combined = np.concatenate(parts)

    segments = split_drop_segments(combined, SR)
    assert len(segments) == 3
    for _offset, seg_audio in segments:
        res = analyze_detailed(seg_audio, SR, {"id": "drop", "temp_c": 25.0})["result"]
        assert res["depth_m"] is not None
        assert abs(res["depth_m"] - 40.0) / 40.0 <= 0.03


def test_aggregate_trials_consistent_disagree_and_no_echo():
    agreeing = [
        {"label": "d1", "result": {"depth_m": 39.8, "confidence": 0.55}},
        {"label": "d2", "result": {"depth_m": 40.1, "confidence": 0.56}},
        {"label": "d3", "result": {"depth_m": 40.0, "confidence": 0.54}},
        {"label": "d4", "result": {"depth_m": 40.2, "confidence": 0.55}},
    ]
    res_ok = aggregate_trials(agreeing)
    assert res_ok["status"] == "consistent"
    assert res_ok["agreeing_trials"] == 4
    assert res_ok["consensus_depth_m"] == pytest.approx(40.05)
    assert res_ok["multi_confidence"] > 0.80

    disagreeing = [
        {"label": "d1", "result": {"depth_m": 15.0, "confidence": 0.60}},
        {"label": "d2", "result": {"depth_m": 45.0, "confidence": 0.60}},
        {"label": "d3", "result": {"depth_m": 95.0, "confidence": 0.60}},
    ]
    res_bad = aggregate_trials(disagreeing)
    assert res_bad["status"] == "disagree"
    assert res_bad["multi_confidence"] < 0.25

    single = [{"label": "d1", "result": {"depth_m": 40.0, "confidence": 0.50}}]
    res_one = aggregate_trials(single)
    assert res_one["status"] == "single_trial"
    assert res_one["multi_confidence"] == pytest.approx(0.35)

    no_echo = [
        {"label": "d1", "result": {"depth_m": None, "confidence": 0.0}},
        {"label": "d2", "result": {"depth_m": None, "confidence": 0.0}},
    ]
    res_none = aggregate_trials(no_echo)
    assert res_none["consensus_depth_m"] is None
    assert res_none["multi_confidence"] == 0.0


def test_streamlit_start_stop_and_multi_drop_session(monkeypatch, tmp_path: Path):
    import borewell.live_serial as serial_mod
    import borewell.live_wifi as wifi_mod

    # 3 drops inside one Start -> Stop stream (18 s total, > 10 s!)
    parts = []
    for seed in (101, 102, 103):
        seg, _, _ = make_recording_full(40.0, 25.0, 25.0, "white", sr=SR, seed=seed)
        parts.append(seg[: 6 * SR])
    combined = np.concatenate(parts)
    pcm = np.round(np.clip(combined, -1, 1) * 32767).astype("<i2")

    header_only = b"HTTP/1.1 200 OK\r\n\r\n" + _encode_packet(T_TEMP, struct.pack("<f", 25.0))
    audio_payload = b"".join(_encode_packet(T_AUDIO, pcm[i:i + 256].tobytes()) for i in range(0, pcm.size, 256))

    class _FakeMultiSocket:
        def __init__(self, initial: bytes) -> None:
            self._data = bytearray(initial)
            self._pos = 0
            self.closed = False

        def setsockopt(self, *_a) -> None:
            pass

        def settimeout(self, _t: float) -> None:
            pass

        def sendall(self, _d: bytes) -> None:
            pass

        def recv(self, n: int) -> bytes:
            if self.closed:
                return b""
            if self._pos >= len(self._data):
                time.sleep(0.01)
                raise TimeoutError("timed out")
            end = min(len(self._data), self._pos + min(65536, max(1, n)))
            out = bytes(self._data[self._pos:end])
            self._pos = end
            return out

        def shutdown(self, _h: int) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    fake = _FakeMultiSocket(header_only)
    real_save = serial_mod.save_recording_pair
    from borewell.live_wifi import LiveWiFiStream

    monkeypatch.setattr(
        wifi_mod,
        "LiveWiFiStream",
        lambda url, auto_reconnect=True: LiveWiFiStream(
            url, buffer_s=15.0, skip_s=0.0, auto_reconnect=auto_reconnect, socket_factory=lambda *a, **kw: fake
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

    next(b for b in at.button if b.key == "connect_wifi_esp32").click().run()
    assert not at.exception

    # Start manual recording (no 10s limit!)
    next(b for b in at.button if b.key == "start_live_capture").click().run()
    assert not at.exception
    fake._data.extend(audio_payload)

    stream = at.session_state["live_stream"]
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline and stream.snapshot().capture_progress_s < 18.0:
        time.sleep(0.02)

    at.run()
    stop_btn = next(b for b in at.button if b.key == "stop_live_capture")
    stop_btn.click().run()
    assert not at.exception

    trials = at.session_state["multi_test_trials"]
    assert len(trials) == 3
    consensus_metric = next(m for m in at.metric if m.label == "Consensus depth")
    assert consensus_metric.value.endswith(" m")

    next(b for b in at.button if b.key == "disconnect_esp32").click().run()
    assert not at.exception


def test_live_stream_armed_release_and_splash_detection(monkeypatch, tmp_path: Path):
    import borewell.live_serial as serial_mod
    import borewell.live_wifi as wifi_mod
    from borewell.live_wifi import LiveWiFiStream

    header_only = b"HTTP/1.1 200 OK\r\n\r\n" + _encode_packet(T_TEMP, struct.pack("<f", 24.5))
    # 0.8s quiet baseline before release, then 0.25s fall (~30 cm), then splash + 0.8s tail
    pre_noise = np.round(40 * np.random.default_rng(1).standard_normal(int(0.8 * SR))).astype("<i2")
    t_sp = np.arange(int(0.05 * SR)) / SR
    splash = (0.6 * np.sin(2 * np.pi * 1000 * t_sp) * np.exp(-t_sp / 0.012) * 32767).astype("<i2")
    post_buf = np.zeros(int(1.2 * SR), dtype="<i2")
    fall_idx = int(0.25 * SR)
    post_buf[fall_idx:fall_idx + splash.size] = splash

    class _FakeArmSocket:
        def __init__(self, initial: bytes) -> None:
            self._data = bytearray(initial)
            self._pos = 0
            self.closed = False

        def setsockopt(self, *_a) -> None:
            pass

        def settimeout(self, _t: float) -> None:
            pass

        def sendall(self, _d: bytes) -> None:
            pass

        def recv(self, n: int) -> bytes:
            if self.closed:
                return b""
            if self._pos >= len(self._data):
                time.sleep(0.01)
                raise TimeoutError("timed out")
            end = min(len(self._data), self._pos + min(65536, max(1, n)))
            out = bytes(self._data[self._pos:end])
            self._pos = end
            return out

        def shutdown(self, _h: int) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    fake = _FakeArmSocket(header_only)
    real_save = serial_mod.save_recording_pair
    monkeypatch.setattr(
        wifi_mod,
        "LiveWiFiStream",
        lambda url, auto_reconnect=True: LiveWiFiStream(
            url, buffer_s=15.0, skip_s=0.0, auto_reconnect=auto_reconnect, socket_factory=lambda *a, **kw: fake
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
    next(b for b in at.button if b.key == "connect_wifi_esp32").click().run()
    next(b for b in at.button if b.key == "start_live_capture").click().run()

    pre_pkts = b"".join(_encode_packet(T_AUDIO, pre_noise[i:i + 256].tobytes()) for i in range(0, pre_noise.size, 256))
    fake._data.extend(pre_pkts)
    stream = at.session_state["live_stream"]
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and stream.snapshot().capture_progress_s < 0.7:
        time.sleep(0.02)

    at.run()
    next(b for b in at.button if b.key == "mark_stone_release").click().run()
    post_pkts = b"".join(_encode_packet(T_AUDIO, post_buf[i:i + 256].tobytes()) for i in range(0, post_buf.size, 256))
    fake._data.extend(post_pkts)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and stream.snapshot().capture_progress_s < 1.9:
        time.sleep(0.02)

    at.run()
    assert not at.exception
    payload = at.session_state.get("live_analysis_payload")
    assert payload is not None
    assert payload["result"]["method"] == "freefall"
    assert payload["result"]["depth_m"] == pytest.approx(0.30, abs=0.06)
    depth_metric = next(m for m in at.metric if "Estimated depth" in m.label)
    assert depth_metric.value.endswith(" cm")
    temp_metric = next(m for m in at.metric if "Water temperature" in m.label)
    assert "24.5" in temp_metric.value
    # Verify drop_release_t_s persisted to metadata JSON on disk
    saved_jsons = list(tmp_path.glob("rec_*.json"))
    assert saved_jsons and "drop_release_t_s" in saved_jsons[0].read_text(encoding="utf-8")

    next(b for b in at.button if b.key == "disconnect_esp32").click().run()


def test_streamlit_acoustic_rim_tap_start_ignores_wifi_lag(monkeypatch, tmp_path: Path):
    import borewell.live_serial as serial_mod
    import borewell.live_wifi as wifi_mod
    from borewell.live_wifi import LiveWiFiStream

    header_only = b"HTTP/1.1 200 OK\r\n\r\n" + _encode_packet(T_TEMP, struct.pack("<f", 25.0))
    rng = np.random.default_rng(19)
    buf = np.round(45 * rng.standard_normal(int(2.4 * SR))).astype(np.int32)
    t_tap = np.arange(int(0.02 * SR)) / SR
    tap = np.round(0.22 * np.sin(2 * np.pi * 1750 * t_tap) * np.exp(-t_tap / 0.004) * 32767).astype(np.int32)
    t_sp = np.arange(int(0.06 * SR)) / SR
    splash = np.round(0.75 * np.sin(2 * np.pi * 680 * t_sp) * np.exp(-t_sp / 0.016) * 32767).astype(np.int32)
    # Place tap at 0.80 s and splash at 1.046 s (dt = 246 ms -> ~29.5 cm)
    buf[int(0.80 * SR):int(0.80 * SR) + tap.size] += tap
    buf[int(1.046 * SR):int(1.046 * SR) + splash.size] += splash
    pcm = np.clip(buf, -32768, 32767).astype("<i2")

    class _FakeTapSocket:
        def __init__(self, initial: bytes) -> None:
            self._data = bytearray(initial)
            self._pos = 0
            self.closed = False

        def setsockopt(self, *_a) -> None:
            pass

        def settimeout(self, _t: float) -> None:
            pass

        def sendall(self, _d: bytes) -> None:
            pass

        def recv(self, n: int) -> bytes:
            if self.closed:
                return b""
            if self._pos >= len(self._data):
                time.sleep(0.01)
                raise TimeoutError("timed out")
            end = min(len(self._data), self._pos + min(65536, max(1, n)))
            out = bytes(self._data[self._pos:end])
            self._pos = end
            return out

        def shutdown(self, _h: int) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    fake = _FakeTapSocket(header_only)
    real_save = serial_mod.save_recording_pair
    monkeypatch.setattr(
        wifi_mod,
        "LiveWiFiStream",
        lambda url, auto_reconnect=True: LiveWiFiStream(
            url, buffer_s=15.0, skip_s=0.0, auto_reconnect=auto_reconnect, socket_factory=lambda *a, **kw: fake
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
    next(b for b in at.button if b.key == "connect_wifi_esp32").click().run()
    next(c for c in at.checkbox if c.key == "live_acoustic_tap_mode").check().run()
    next(b for b in at.button if b.key == "start_live_capture").click().run()

    pkts = b"".join(_encode_packet(T_AUDIO, pcm[i:i + 256].tobytes()) for i in range(0, pcm.size, 256))
    fake._data.extend(pkts)
    stream = at.session_state["live_stream"]
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and stream.snapshot().capture_progress_s < 2.3:
        time.sleep(0.02)

    # Without ever pressing Release Stone, auto-stop detects tap -> splash and solves ~29.5 cm
    at.run()
    assert not at.exception
    payload = at.session_state.get("live_analysis_payload")
    assert payload is not None
    assert payload["result"]["method"] == "freefall"
    assert payload["result"]["depth_m"] == pytest.approx(0.295, abs=0.03)
    saved_jsons = list(tmp_path.glob("rec_*.json"))
    saved_txt = saved_jsons[0].read_text(encoding="utf-8")
    assert '"release_mode": "acoustic_tap"' in saved_txt and "drop_release_t_s" in saved_txt

    next(b for b in at.button if b.key == "disconnect_esp32").click().run()
