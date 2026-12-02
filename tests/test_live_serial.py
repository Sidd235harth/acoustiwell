"""Unit tests for live ESP32 serial parsing, capture buffer, and dashboard integration."""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest

from borewell.live_serial import (
    HDR,
    LiveSerialStream,
    PacketParser,
    SR,
    T_AUDIO,
    T_TEMP,
    level_stats,
    next_recording_id,
    save_recording_pair,
)
from borewell.pipeline import analyze, analyze_signal
from borewell.synthetic import make_recording
from test_contract import validate_meta


def _encode_packet(ptype: int, payload: bytes) -> bytes:
    return HDR + bytes([ptype]) + struct.pack("<H", len(payload)) + payload


class _FakeSerial:
    """In-memory serial stub feeding framed ESP32 packets in small chunks."""

    def __init__(self, stream_bytes: bytes, chunk_size: int = 128) -> None:
        self._data = stream_bytes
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


def test_packet_parser_resyncs_and_parses_audio_and_temp():
    parser = PacketParser()
    pcm = np.array([100, -200, 300, -400], dtype="<i2").tobytes()
    temp = struct.pack("<f", 26.25)
    # Include leading garbage + false 0xA5 0x5A header with invalid length
    raw = b"\x00\xff\xa5\x5a\x01\x09\x00" + _encode_packet(T_AUDIO, pcm) + _encode_packet(T_TEMP, temp)

    packets = []
    for i in range(0, len(raw), 5):
        packets.extend(parser.feed(raw[i:i + 5]))

    assert len(packets) == 2
    assert packets[0][0] == T_AUDIO
    assert np.array_equal(np.frombuffer(packets[0][1], dtype="<i2"), np.array([100, -200, 300, -400], dtype="<i2"))
    assert packets[1][0] == T_TEMP
    assert np.isclose(struct.unpack("<f", packets[1][1])[0], 26.25)


def test_save_recording_pair_matches_contract_and_increments_ids(tmp_path: Path):
    audio = (np.sin(2 * np.pi * 440 * np.arange(SR) / SR) * 5000).astype(np.int16)
    wav1, meta1_path, meta1 = save_recording_pair(
        tmp_path, audio, temp_c=25.5, true_depth_m=30.0, location="test_pipe", noise_condition="quiet"
    )
    wav2, _, meta2 = save_recording_pair(
        tmp_path, audio, temp_c=25.6, true_depth_m=None, location="test_pipe", noise_condition="pump", notes="ok"
    )

    assert wav1.name == "rec_0001.wav"
    assert wav2.name == "rec_0002.wav"
    assert next_recording_id(tmp_path) == "rec_0003"
    validate_meta(meta1)
    validate_meta(meta2)
    loaded_meta = json.loads(meta1_path.read_text(encoding="utf-8"))
    assert loaded_meta["temp_c"] == 25.5
    loaded_audio, sr = sf.read(wav1, dtype="int16")
    assert sr == SR and np.array_equal(loaded_audio, audio)


def test_level_stats_handles_empty_and_nonzero_audio():
    db_empty, peak_empty = level_stats(np.empty(0, dtype=np.int16))
    assert db_empty == -180.0 and peak_empty == 0
    tone = np.full(100, 16384, dtype=np.int16)
    db_tone, peak_tone = level_stats(tone)
    assert np.isclose(db_tone, -6.0206, atol=0.05) and peak_tone == 16384


def test_live_serial_stream_skip_buffer_and_capture():
    skip_samples = int(0.5 * SR)
    keep_samples = int(1.5 * SR)
    head = np.full(skip_samples, 9999, dtype="<i2")
    body = (np.arange(keep_samples, dtype=np.int64) % 5000).astype("<i2")
    stream_bytes = bytearray()
    stream_bytes.extend(_encode_packet(T_TEMP, struct.pack("<f", 27.25)))
    all_samples = np.concatenate([head, body])
    for i in range(0, all_samples.size, 256):
        stream_bytes.extend(_encode_packet(T_AUDIO, all_samples[i:i + 256].tobytes()))

    fake = _FakeSerial(bytes(stream_bytes), chunk_size=1024)
    stream = LiveSerialStream("COM_FAKE", buffer_s=2.0, skip_s=0.5, serial_factory=lambda *a, **kw: fake)

    with stream:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = stream.snapshot(preview_s=1.0)
            if snap.buffered_s >= 1.5 and snap.temp_c is not None:
                break
            time.sleep(0.02)

        snap = stream.snapshot(preview_s=1.0)
        assert snap.connected
        assert np.isclose(snap.temp_c, 27.25)
        assert snap.buffered_s >= 1.5
        tail = stream.snapshot_last(1.0)
        assert tail is not None and tail.size == SR
        assert np.array_equal(tail, body[-SR:])

        # Now feed 0.5 s more into an explicit capture
        extra = np.full(int(0.5 * SR), 1234, dtype="<i2")
        stream.start_capture(0.5)
        extra_bytes = b"".join(
            _encode_packet(T_AUDIO, extra[i:i + 256].tobytes()) for i in range(0, extra.size, 256)
        )
        fake._data += extra_bytes

        deadline = time.monotonic() + 3.0
        captured = None
        while time.monotonic() < deadline:
            captured = stream.take_capture()
            if captured is not None:
                break
            time.sleep(0.02)
        assert captured is not None
        assert captured.size == int(0.5 * SR)
        assert np.array_equal(captured, extra)

    assert fake.closed


def test_analyze_signal_matches_analyze(tmp_path: Path):
    audio, meta = make_recording(40, 25, 25, seed=7)
    wav = tmp_path / "rec_0001.wav"
    meta_path = tmp_path / "rec_0001.json"
    sf.write(wav, audio, meta["sample_rate"], subtype="PCM_16")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    file_res = analyze(wav, meta_path)
    loaded, sr = sf.read(wav, dtype="float32")
    mem_res = analyze_signal(loaded, sr, meta)
    assert file_res == mem_res


def test_analyze_signal_ignores_weak_pre_splash_bump():
    audio, meta = make_recording(40, 25, 25, seed=7)
    # Inject a weak handling bump near 0.25 s before the true splash
    bump_i = int(0.25 * SR)
    t = np.arange(int(0.03 * SR)) / SR
    bump = 0.2 * np.sin(2 * np.pi * 800 * t) * np.exp(-t / 0.008)
    audio[bump_i:bump_i + bump.size] += bump.astype(np.float32)

    res = analyze_signal(audio, SR, meta)
    assert res["depth_m"] is not None
    assert abs(res["depth_m"] - 40) / 40 <= 0.02


def test_analyze_signal_detects_non_phase_locked_echo_train():
    rng = np.random.default_rng(42)
    n = 10 * SR
    audio = (0.005 * rng.standard_normal(n)).astype(np.float32)
    t_env = np.arange(int(0.04 * SR)) / SR
    env = np.exp(-t_env / 0.008) * np.minimum(1.0, t_env / 0.001)
    # Three independent-phase noise bursts (splash + 2 echoes at 0.200 s spacing -> ~34.7 m)
    for idx, (t0, amp) in enumerate(((2.0, 0.7), (2.2, 0.35), (2.4, 0.18))):
        i0 = int(t0 * SR)
        burst = rng.standard_normal(env.size) * env
        burst /= np.max(np.abs(burst))
        audio[i0:i0 + env.size] += (amp * burst).astype(np.float32)

    res = analyze_signal(audio, SR, {"id": "real_like", "temp_c": 25.0})
    assert res["depth_m"] is not None
    expected = 346.45 * 0.200 / 2.0
    assert abs(res["depth_m"] - expected) / expected <= 0.03
    assert res["echo_count"] == 2


def test_streamlit_app_renders_modes_without_errors():
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    # Switch between input sources on Analyze page
    mode_radio = next(r for r in at.radio if r.label == "Input source")
    mode_radio.set_value("Upload files").run()
    assert not at.exception

    mode_radio = next(r for r in at.radio if r.label == "Input source")
    mode_radio.set_value("Project data").run()
    assert not at.exception

    # Switch sidebar pages
    nav_radio = next(r for r in at.radio if r.label == "Workspace")
    nav_radio.set_value("Compare").run()
    assert not at.exception

    nav_radio = next(r for r in at.radio if r.label == "Workspace")
    nav_radio.set_value("History").run()
    assert not at.exception


def test_streamlit_live_esp32_connect_and_snapshot(monkeypatch, tmp_path: Path):
    import borewell.live_serial as live_mod

    audio, _ = make_recording(40, 25, 25, seed=11)
    pcm = np.round(np.clip(audio, -1, 1) * 32767).astype("<i2")
    raw = bytearray()
    raw.extend(_encode_packet(T_TEMP, struct.pack("<f", 25.5)))
    for i in range(0, pcm.size, 256):
        raw.extend(_encode_packet(T_AUDIO, pcm[i:i + 256].tobytes()))

    fake = _FakeSerial(bytes(raw), chunk_size=32768)
    real_save = live_mod.save_recording_pair
    monkeypatch.setattr(live_mod, "list_serial_ports", lambda: [("COM_TEST", "Mock ESP32")])
    monkeypatch.setattr(
        live_mod,
        "LiveSerialStream",
        lambda port, baud=921600: LiveSerialStream(
            port, baud=baud, buffer_s=12.0, skip_s=0.0, serial_factory=lambda *a, **kw: fake
        ),
    )
    monkeypatch.setattr(
        live_mod,
        "save_recording_pair",
        lambda _out_dir, *args, **kwargs: real_save(tmp_path, *args, **kwargs),
    )

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception

    transport_radio = next(r for r in at.radio if r.key == "esp32_transport")
    transport_radio.set_value("USB Serial").run()
    assert not at.exception

    connect_btn = next(b for b in at.button if b.key == "connect_esp32")
    connect_btn.click().run()
    assert not at.exception

    deadline = time.monotonic() + 3.0
    stream = at.session_state["live_stream"]
    while time.monotonic() < deadline and stream.snapshot().buffered_s < 10.0:
        time.sleep(0.02)

    at.run()
    assert not at.exception
    snap_btn = next(b for b in at.button if b.key == "snapshot_live_buffer")
    assert not snap_btn.disabled
    snap_btn.click().run()
    assert not at.exception
    assert (tmp_path / "rec_0001.wav").exists()
    assert (tmp_path / "rec_0001.json").exists()
    assert at.session_state["live_analysis_payload"]["result"]["depth_m"] is not None

    disc_btn = next(b for b in at.button if b.key == "disconnect_esp32")
    disc_btn.click().run()
    assert not at.exception
    assert fake.closed
