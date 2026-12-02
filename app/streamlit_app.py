"""Streamlit dashboard for borewell depth analysis with live ESP32 serial support."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import serial
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from borewell.live_serial import (  # noqa: E402
    DEFAULT_BAUD,
    NOISE_CONDITIONS,
    SR,
    BasePacketStream,
    LiveSerialStream,
    list_serial_ports,
    save_recording_pair,
)
from borewell.live_wifi import (  # noqa: E402
    DEFAULT_STREAM_URL,
    DEFAULT_WIFI_PASS,
    DEFAULT_WIFI_SSID,
    LiveWiFiStream,
    probe_wifi_status,
)
from borewell.pipeline import analyze_detailed  # noqa: E402

HISTORY_PATH = ROOT / "results" / "history.csv"
COMPARE_PATH = ROOT / "results" / "compare.csv"
RAW_DATA_DIR = ROOT / "data" / "raw"
SYNTHETIC_DATA_DIR = ROOT / "data" / "synthetic"


def analyze_audio(audio: np.ndarray, sr: int, meta: dict, default_id: str = "upload") -> dict:
    """Analyze audio with the validated threshold pipeline and return result, events, and diagnostics."""
    return analyze_detailed(audio, sr, meta, detector="threshold", default_id=default_id)


def _build_analysis_payload(
    audio: np.ndarray,
    sr: int,
    meta: dict,
    default_id: str,
    saved_path: str | None = None,
) -> dict:
    """Run detailed pipeline analysis and assemble the dashboard payload."""
    detailed = analyze_audio(audio, sr, meta, default_id=default_id)
    return {
        "audio": audio,
        "sr": sr,
        "meta": meta,
        "result": detailed["result"],
        "events": detailed["events"],
        "diagnostics": detailed["diagnostics"],
        "saved_path": saved_path,
    }


def downsample_waveform(audio: np.ndarray, sr: int, max_bins: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """Compute a min/max envelope so large audio waveforms plot smoothly."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = arr.size
    if n == 0 or n <= max_bins * 2:
        return np.arange(n, dtype=np.float32) / sr, arr
    step = max(1, n // max_bins)
    blocks = arr[: (n // step) * step].reshape(-1, step)
    centers = (np.arange(blocks.shape[0], dtype=np.float32) + 0.5) * step / sr
    times = np.repeat(centers, 2)
    amps = np.empty(blocks.shape[0] * 2, dtype=np.float32)
    amps[0::2] = blocks.min(axis=1)
    amps[1::2] = blocks.max(axis=1)
    return times, amps


def build_waveform_figure(
    audio: np.ndarray,
    sr: int,
    events: list[dict] | None = None,
    height: int = 350,
    max_bins: int = 1500,
) -> go.Figure:
    """Create a Plotly waveform figure with optional splash/echo markers."""
    times, amps = downsample_waveform(audio, sr, max_bins=max_bins)
    fig = go.Figure(
        go.Scatter(x=times, y=amps, mode="lines", name="Audio", line={"color": "#087f75", "width": 1})
    )
    colors = {"splash": "#e69c3a", "echo": "#2279a5"}
    for event in events or []:
        fig.add_vline(
            x=event["t_s"],
            line_dash="dash",
            line_color=colors.get(event["type"], "#758a83"),
            annotation_text=event["type"],
            annotation_position="top",
        )
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 25, "b": 10},
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font={"color": "#315452"},
        showlegend=False,
    )
    return fig


def apply_theme() -> None:
    """Apply the dashboard's color palette and compact card styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
        :root { --ink: #173b3b; --muted: #66817d; --teal: #087f75; --mint: #dff3e9; --sand: #f8f6ef; }
        .stApp { background: #f5f7f3; color: var(--ink); }
        h1, h2, h3 { font-family: 'Manrope', sans-serif; color: var(--ink); letter-spacing: -0.035em; }
        p, label, [data-testid="stMarkdownContainer"] { font-family: 'DM Sans', sans-serif; }
        [data-testid="stSidebar"] { background: #123d3c; }
        [data-testid="stSidebar"] * { color: #eef8f1 !important; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .45rem .7rem; }
        .hero { padding: 2.1rem 2.2rem; border-radius: 24px; color: #f5fff8;
          background: radial-gradient(circle at 85% 15%, #39aa8a 0, transparent 28%), linear-gradient(120deg,#123d3c,#17695f 62%,#228777);
          margin: .4rem 0 1.5rem; box-shadow: 0 14px 35px #123d3c20; }
        .hero h1 { color: white; font-size: clamp(2rem,4vw,3.15rem); margin: .25rem 0 .5rem; }
        .hero p { color: #d6eee4; max-width: 660px; margin-bottom: 0; font-size: 1.05rem; }
        .eyebrow { text-transform: uppercase; font-size: .75rem; letter-spacing: .15em; font-weight: 700; color: #a9e0c8; }
        .section-label { color: var(--muted); text-transform: uppercase; font-size: .76rem; letter-spacing: .13em; font-weight: 700; }
        div[data-testid="stMetric"] { background: white; border: 1px solid #e5ece5; padding: 1rem 1.1rem; border-radius: 16px; box-shadow: 0 5px 18px #123d3c08; }
        div[data-testid="stMetricLabel"] p { color: #66817d; font-weight: 600; }
        div[data-testid="stMetricValue"] { color: #087f75; font-family: 'Manrope',sans-serif; }
        .stButton > button { border-radius: 11px; border: 0; background: #087f75; color: white; font-weight: 700; padding: .55rem 1rem; }
        .stButton > button:hover { background: #06675f; color: white; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def show_header(title: str, subtitle: str, eyebrow: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def save_result(result: dict) -> None:
    """Append a result row to the local history CSV."""
    row = {key: value for key, value in result.items() if key != "events"}
    row["flags"] = ",".join(row["flags"])
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if HISTORY_PATH.exists():
        new_row = pd.concat([pd.read_csv(HISTORY_PATH), new_row], ignore_index=True)
    new_row.to_csv(HISTORY_PATH, index=False)


def disconnect_live_stream() -> None:
    """Close any active ESP32 serial stream stored in session state."""
    stream = st.session_state.pop("live_stream", None)
    if stream is not None:
        stream.close()


def _finalize_live_audio(
    audio_int16: np.ndarray,
    live_temp_c: float | None,
    manual_temp_c: float | None,
    true_depth_input: float,
    location: str,
    noise_condition: str,
    notes: str,
    transport: str = "wifi",
) -> dict:
    """Save captured live audio + metadata to data/raw and analyze it."""
    used_temp = live_temp_c if live_temp_c is not None else manual_temp_c
    note_parts = [f"transport={transport}"]
    if notes.strip():
        note_parts.append(notes.strip())
    if live_temp_c is None and manual_temp_c is not None:
        note_parts.append(f"manual_temp_c={manual_temp_c:.1f}")
    elif live_temp_c is None:
        note_parts.append("temp_sensor=missing")
    true_depth_m = float(true_depth_input) if true_depth_input > 0 else None
    wav_path, _, meta = save_recording_pair(
        RAW_DATA_DIR,
        audio_int16,
        temp_c=used_temp,
        true_depth_m=true_depth_m,
        location=location or "live_capture",
        noise_condition=noise_condition,
        notes="; ".join(note_parts),
    )
    audio_f32 = np.clip(audio_int16.astype(np.float32) / 32768.0, -1.0, 1.0)
    try:
        saved_label = str(wav_path.relative_to(ROOT))
    except ValueError:
        saved_label = str(wav_path)
    return _build_analysis_payload(audio_f32, SR, meta, default_id=meta["id"], saved_path=saved_label)


@st.fragment(run_every=0.5)
def render_live_telemetry_fragment(
    duration_s: float,
    manual_temp_c: float | None,
    true_depth_input: float,
    location: str,
    noise_condition: str,
    notes: str,
) -> None:
    """Continuously poll the connected ESP32 buffer and update live telemetry."""
    stream: BasePacketStream | None = st.session_state.get("live_stream")
    if stream is None:
        return

    snap = stream.snapshot(preview_s=4.0, meter_s=0.5)
    if snap.error:
        st.error(f"ESP32 {snap.transport} connection lost: {snap.error}")
        disconnect_live_stream()
        return

    if snap.reconnecting:
        st.warning(f"Wi-Fi signal interrupted on `{snap.port}` — attempting automatic reconnect…")

    captured = stream.take_capture()
    if captured is not None:
        st.session_state["live_analysis_payload"] = _finalize_live_audio(
            captured,
            snap.temp_c,
            manual_temp_c,
            true_depth_input,
            location,
            noise_condition,
            notes,
            transport=snap.transport,
        )
        st.rerun(scope="app")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Live temperature", f"{snap.temp_c:.1f} °C" if snap.temp_c is not None else "Waiting…")
    c2.metric("Live level", f"{snap.rms_dbfs:.1f} dBFS" if snap.buffered_s > 0 else "—")
    c3.metric("Peak sample", f"{snap.peak} / 32767")
    rate_label = "Reconnecting…" if snap.reconnecting else (
        f"{snap.sample_rate_hz:,.0f} Hz" if snap.sample_rate_hz > 0 else "Connecting…"
    )
    c4.metric("Stream rate", rate_label)

    if snap.peak >= 32000:
        st.warning("Clipping detected on live input (peak >= 32000).")

    st.plotly_chart(
        build_waveform_figure(snap.preview_audio, SR, height=230, max_bins=800),
        width="stretch",
        key="live_preview_chart",
    )

    if snap.capture_active:
        frac = min(1.0, snap.capture_progress_s / max(snap.capture_target_s, 1e-6))
        st.progress(
            frac,
            text=f"Recording live drop: {snap.capture_progress_s:.1f} / {snap.capture_target_s:.1f} s — Drop stone ~2 s after start",
        )
        if st.button("Cancel recording", key="cancel_live_capture"):
            stream.cancel_capture()
            st.rerun(scope="fragment")
    else:
        act_left, act_right = st.columns(2)
        with act_left:
            if st.button(f"Record {duration_s:.0f} s Drop & Analyze", type="primary", key="start_live_capture"):
                stream.start_capture(duration_s)
                st.rerun(scope="fragment")
        with act_right:
            can_snapshot = snap.buffered_s >= duration_s
            if st.button(
                f"Analyze Last {duration_s:.0f} s Buffer",
                disabled=not can_snapshot,
                key="snapshot_live_buffer",
            ):
                buffered = stream.snapshot_last(duration_s)
                if buffered is not None:
                    st.session_state["live_analysis_payload"] = _finalize_live_audio(
                        buffered,
                        snap.temp_c,
                        manual_temp_c,
                        true_depth_input,
                        location,
                        noise_condition,
                        notes,
                        transport=snap.transport,
                    )
                    st.rerun(scope="app")
        if not can_snapshot:
            st.caption(f"Rolling buffer filling ({snap.buffered_s:.1f} / {duration_s:.1f} s)…")


def _render_wifi_controls(active_stream: BasePacketStream | None, is_connected: bool) -> None:
    """Render wireless ESP32 Access Point connection controls."""
    with st.expander("Wireless connection setup (ESP32 Access Point)", expanded=not is_connected):
        st.markdown(
            f"1. Power the ESP32 from a **power bank** (flashed with `firmware/esp32_wifi/esp32_wifi.ino`).\n"
            f"2. On this laptop, join Wi-Fi network **`{DEFAULT_WIFI_SSID}`** (password: **`{DEFAULT_WIFI_PASS}`**).\n"
            f"3. Keep the stream URL as **`{DEFAULT_STREAM_URL}`** and click **Connect**."
        )

    url_col, check_col, action_col = st.columns([2.3, 1, 1.2], vertical_alignment="bottom")
    with url_col:
        default_url = getattr(active_stream, "stream_url", DEFAULT_STREAM_URL)
        stream_url = st.text_input(
            "ESP32 Wi-Fi stream URL",
            value=default_url,
            disabled=is_connected,
            key="wifi_stream_url",
        )
    auto_reconnect = st.checkbox(
        "Auto-reconnect on Wi-Fi drop",
        value=True,
        disabled=is_connected,
        key="wifi_auto_reconnect",
    )
    with check_col:
        if st.button("Check AP", disabled=is_connected, key="check_wifi_ap"):
            try:
                status = probe_wifi_status(stream_url)
                temp_str = f"{status['temp_c']} °C" if status.get("temp_c") is not None else "no temp yet"
                st.toast(f"ESP32 reachable ({status.get('sample_rate', SR)} Hz, {temp_str})")
            except (OSError, ValueError, ConnectionError) as exc:
                st.error(f"Cannot reach ESP32 at `{stream_url}`: {exc}")
    with action_col:
        if is_connected:
            if st.button("Disconnect", key="disconnect_esp32"):
                disconnect_live_stream()
                st.rerun()
        elif st.button("Connect", type="primary", key="connect_wifi_esp32"):
            disconnect_live_stream()
            try:
                stream = LiveWiFiStream(stream_url, auto_reconnect=auto_reconnect)
                stream.start()
                st.session_state["live_stream"] = stream
                st.rerun()
            except (OSError, ValueError, ConnectionError) as exc:
                st.error(f"Could not connect to {stream_url}: {exc}")


def _render_serial_controls(active_stream: BasePacketStream | None, is_connected: bool) -> None:
    """Render legacy USB serial connection controls."""
    port_col, refresh_col, action_col = st.columns([2.2, 1, 1.2], vertical_alignment="bottom")
    ports = list_serial_ports()
    port_options = [device for device, _ in ports]
    port_labels = {device: f"{device} — {desc}" for device, desc in ports}

    with refresh_col:
        st.button("Refresh ports", key="refresh_serial_ports")

    with port_col:
        if port_options:
            default_idx = 0
            if getattr(active_stream, "transport", None) == "serial" and active_stream.port in port_options:
                default_idx = port_options.index(active_stream.port)
            selected_port = st.selectbox(
                "Serial port",
                port_options,
                index=default_idx,
                format_func=lambda p: port_labels.get(p, p),
                disabled=is_connected,
            )
        else:
            selected_port = None
            st.info("No USB serial ports detected. Switch to Wi-Fi (Wireless) or plug in USB.")

    with action_col:
        if is_connected:
            if st.button("Disconnect", key="disconnect_esp32"):
                disconnect_live_stream()
                st.rerun()
        elif st.button("Connect", type="primary", disabled=selected_port is None, key="connect_esp32"):
            disconnect_live_stream()
            try:
                stream = LiveSerialStream(selected_port, baud=DEFAULT_BAUD)
                stream.start()
                st.session_state["live_stream"] = stream
                st.rerun()
            except (serial.SerialException, OSError) as exc:
                st.error(f"Could not open {selected_port}: {exc}")


def render_live_esp32_source() -> dict | None:
    """Render live ESP32 connection controls (Wi-Fi AP or USB serial) and return captured analysis."""
    st.markdown("### Live ESP32 stream")
    st.caption("Receive live INMP441 audio and DS18B20 temperature wirelessly over Wi-Fi (or via USB serial).")

    active_stream: BasePacketStream | None = st.session_state.get("live_stream")
    is_connected = active_stream is not None and active_stream.is_running
    default_transport = 1 if is_connected and getattr(active_stream, "transport", None) == "serial" else 0
    transport = st.radio(
        "Connection",
        ["Wi-Fi (Wireless)", "USB Serial"],
        index=default_transport,
        horizontal=True,
        disabled=is_connected,
        key="esp32_transport",
    )

    if transport == "Wi-Fi (Wireless)":
        _render_wifi_controls(active_stream, is_connected)
    else:
        _render_serial_controls(active_stream, is_connected)

    with st.expander("Recording settings", expanded=not is_connected):
        s1, s2, s3 = st.columns(3)
        with s1:
            location = st.text_input("Location", value="live_test", key="live_location")
            noise_condition = st.selectbox("Noise condition", list(NOISE_CONDITIONS), key="live_noise")
        with s2:
            duration_s = float(
                st.number_input("Capture window (s)", min_value=3.0, max_value=15.0, value=10.0, step=1.0, key="live_duration")
            )
            true_depth_input = float(
                st.number_input("True depth (m, 0 = unknown)", min_value=0.0, max_value=300.0, value=0.0, step=0.5, key="live_true_depth")
            )
        with s3:
            use_manual_temp = st.checkbox(
                "Manual temp override (if DS18B20 missing)",
                value=False,
                key="live_use_manual_temp",
            )
            manual_temp_val = float(
                st.number_input(
                    "Manual temp (°C)",
                    min_value=-20.0,
                    max_value=60.0,
                    value=25.0,
                    step=0.5,
                    disabled=not use_manual_temp,
                    key="live_manual_temp",
                )
            )
            notes = st.text_input("Notes (optional)", value="", key="live_notes")

    manual_temp_c = manual_temp_val if use_manual_temp else None
    if is_connected:
        render_live_telemetry_fragment(
            duration_s=duration_s,
            manual_temp_c=manual_temp_c,
            true_depth_input=true_depth_input,
            location=location,
            noise_condition=noise_condition,
            notes=notes,
        )
    else:
        st.info("Click **Connect** to stream live INMP441 audio and DS18B20 temperature from your ESP32.")

    return st.session_state.get("live_analysis_payload")


def render_upload_source() -> dict | None:
    """Render file upload widgets and return analyzed payload when both files are provided."""
    intro, workflow = st.columns([1.35, 1], gap="large")
    with intro:
        st.markdown("### Start with a recording")
        st.caption("Upload the WAV and its metadata JSON. The analysis runs locally in this app.")
        audio_file = st.file_uploader("Audio recording · WAV", type=["wav"], key="audio")
        meta_file = st.file_uploader("Recording details · JSON", type=["json"], key="metadata")
    with workflow:
        st.markdown("### What happens next")
        st.markdown(
            "**01 · Find events**  \nDetect the splash and candidate echoes.\n\n"
            "**02 · Validate & refine**  \nFilter false peaks and refine delay with sub-sample correlation.\n\n"
            "**03 · Estimate depth**  \nApply the speed of sound at the recorded temperature."
        )
        st.caption("Metadata `temp_c` is recommended (falls back to 20.0 °C with `no_temp` flag if missing).")

    if not (audio_file and meta_file):
        st.info("Add both files to see your analysis here.", icon="⬆️")
        return None

    try:
        import soundfile as sf

        audio, sample_rate = sf.read(audio_file, dtype="float32")
        meta = json.loads(meta_file.getvalue())
        if not isinstance(meta, dict):
            raise ValueError("Metadata JSON must contain an object.")
        return _build_analysis_payload(audio, sample_rate, meta, default_id=Path(audio_file.name).stem)
    except (ValueError, TypeError, json.JSONDecodeError, RuntimeError) as error:
        st.error(f"Could not analyze these files: {error}")
        return None


def list_project_recordings() -> list[tuple[str, Path, Path]]:
    """List paired WAV + JSON recordings from data/raw and data/synthetic."""
    entries: list[tuple[str, Path, Path]] = []
    for folder, label, reverse in ((RAW_DATA_DIR, "raw", True), (SYNTHETIC_DATA_DIR, "synthetic", False)):
        if not folder.exists():
            continue
        metas = [p for p in sorted(folder.glob("rec_*.json"), reverse=reverse) if not p.name.endswith(".labels.json")]
        for meta_path in metas:
            wav_path = meta_path.with_suffix(".wav")
            if wav_path.exists():
                entries.append((f"{label}/{meta_path.stem}", wav_path, meta_path))
    return entries


def render_project_data_source() -> dict | None:
    """Allow selecting an existing recording pair from data/raw or data/synthetic."""
    entries = list_project_recordings()
    if not entries:
        st.info("No saved recordings found in `data/raw/` or `data/synthetic/` yet.")
        return None

    labels = [label for label, _, _ in entries]
    chosen = st.selectbox("Select a recording from data/", labels, key="project_data_choice")
    _, wav_path, meta_path = entries[labels.index(chosen)]

    try:
        import soundfile as sf

        audio, sample_rate = sf.read(wav_path, dtype="float32")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return _build_analysis_payload(
            audio,
            sample_rate,
            meta,
            default_id=wav_path.stem,
            saved_path=str(wav_path.relative_to(ROOT)),
        )
    except (ValueError, TypeError, json.JSONDecodeError, RuntimeError, OSError) as error:
        st.error(f"Could not analyze {chosen}: {error}")
        return None


def _render_diagnostics_tab(diagnostics: dict) -> None:
    """Display signal conditioning stats, candidate rejection reasons, and depth inputs."""
    sig = diagnostics.get("signal_and_thresholds", {})
    st.markdown("#### Signal & detection thresholds")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Sample rate", f"{sig.get('sample_rate_hz', 0):,} Hz")
    s2.metric("Duration", f"{sig.get('duration_s', 0):.2f} s")
    s3.metric("Raw peak", f"{sig.get('raw_peak_amplitude', 0):.3f}")
    s4.metric("Adaptive threshold", f"{sig.get('adaptive_threshold', 0):.4f}")
    st.caption(
        f"Bandpass: {sig.get('bandpass_hz')} Hz · Frame: {sig.get('frame_ms')} ms · "
        f"Min gap: {sig.get('min_gap_ms')} ms · Floor: {sig.get('threshold_floor')} · "
        f"Baseline median: {sig.get('baseline_median')} · MAD: {sig.get('mad')}"
    )

    st.markdown("#### Candidate events & rejection reasons")
    candidates = diagnostics.get("candidates", [])
    if candidates:
        rows = [
            {
                **{k: v for k, v in row.items() if k != "rejection_reasons"},
                "rejection_reasons": ", ".join(row.get("rejection_reasons", [])) or "—",
            }
            for row in candidates
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.caption("No peaks crossed the adaptive threshold.")

    st.markdown("#### Depth calculation inputs")
    st.json(diagnostics.get("depth_inputs", {}))


def render_analysis_result(payload: dict) -> None:
    """Render estimated depth, delay, audio playback, waveform, used events, and diagnostics."""
    audio = np.asarray(payload["audio"], dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    sample_rate = int(payload["sr"])
    meta = payload["meta"]
    result = payload["result"]
    events_used = payload.get("events", [])
    diagnostics = payload.get("diagnostics", {})
    saved_path = payload.get("saved_path")

    st.divider()
    st.markdown('<div class="section-label">Analysis result</div>', unsafe_allow_html=True)
    st.markdown(f"## {result['id']}")
    if saved_path:
        st.caption(f"Recording file: `{saved_path}`")

    a, b, c, d = st.columns(4)
    a.metric("Estimated depth", f"{result['depth_m']:.2f} m" if result["depth_m"] is not None else "No estimate")
    b.metric("Echo delay", f"{result['delay_s'] * 1000:.1f} ms" if result["delay_s"] is not None else "—")
    c.metric("Confidence", f"{result['confidence']:.0%}")
    d.metric("Echoes found", result["echo_count"])

    if result["flags"]:
        st.warning(" · ".join(flag.replace("_", " ").title() for flag in result["flags"]))
    if diagnostics.get("failure_reason"):
        st.info(f"**Why no estimate was produced:** {diagnostics['failure_reason']}")

    st.audio(np.clip(audio, -1.0, 1.0), sample_rate=sample_rate)

    waveform_tab, event_tab, diag_tab = st.tabs(["Waveform", "Events used", "Diagnostics"])
    with waveform_tab:
        st.plotly_chart(
            build_waveform_figure(audio, sample_rate, events_used, height=350, max_bins=2000),
            width="stretch",
        )
    with event_tab:
        if events_used:
            st.dataframe(pd.DataFrame(events_used), width="stretch", hide_index=True)
        else:
            st.caption("No events were used for estimation.")
    with diag_tab:
        _render_diagnostics_tab(diagnostics)

    left, _ = st.columns([1, 3])
    with left:
        if st.button("Save result", type="primary", key=f"save_result_{result['id']}"):
            save_result(result)
            st.success("Saved to analysis history.")

    temp_label = f"{meta['temp_c']} °C" if meta.get("temp_c") is not None else "20.0 °C (fallback)"
    st.caption(f"Sound speed used: {result['c_mps']:.1f} m/s at {temp_label} · Detector: {result['detector']}")


def render_analyze_page() -> None:
    show_header(
        "Know what’s below.",
        "Stream live from your ESP32 or analyze saved borewell splash-echo recordings.",
        "Borewell acoustics · analysis workspace",
    )
    mode = st.radio(
        "Input source",
        ["Live ESP32", "Upload files", "Project data"],
        horizontal=True,
        key="analyze_source_mode",
    )
    if mode == "Live ESP32":
        payload = render_live_esp32_source()
    elif mode == "Upload files":
        payload = render_upload_source()
    else:
        payload = render_project_data_source()

    if payload is not None:
        render_analysis_result(payload)


def render_compare_page() -> None:
    show_header("Compare performance.", "Review detector results across noise conditions.", "Evaluation")
    if not COMPARE_PATH.exists():
        st.info("No comparison file yet. Add benchmark results at `results/compare.csv` to explore detector performance.")
        return
    data = pd.read_csv(COMPARE_PATH)
    st.markdown("### Benchmark results")
    if "noise_condition" in data.columns:
        conditions = ["All conditions", *sorted(data["noise_condition"].dropna().unique())]
        selected = st.selectbox("Noise condition", conditions)
        if selected != "All conditions":
            data = data[data["noise_condition"] == selected]
    st.dataframe(data, width="stretch", hide_index=True)
    numeric_columns = data.select_dtypes(include="number").columns.tolist()
    if "detector" in data.columns and numeric_columns:
        metric = st.selectbox("Chart metric", numeric_columns)
        chart_data = data.groupby("detector", as_index=True)[metric].mean()
        st.bar_chart(chart_data, color="#087f75")


def render_history_page() -> None:
    show_header("Your analysis history.", "Saved estimates stay in this project’s local results folder.", "Saved work")
    if not HISTORY_PATH.exists():
        st.info("Your saved analyses will appear here.")
        return
    data = pd.read_csv(HISTORY_PATH)
    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.markdown(f"### {len(data)} saved {'analysis' if len(data) == 1 else 'analyses'}")
    with top_right:
        st.download_button("Download CSV", data.to_csv(index=False), "borewell_history.csv", "text/csv")
    st.dataframe(data, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Borewell · Depth analysis", page_icon="💧", layout="wide")
    apply_theme()
    with st.sidebar:
        st.markdown("## 💧 Borewell")
        st.caption("Acoustic depth analysis")
        page = st.radio("Workspace", ["Analyze", "Compare", "History"], label_visibility="collapsed")
        stream: BasePacketStream | None = st.session_state.get("live_stream")
        if stream is not None and stream.is_running:
            snap = stream.snapshot(preview_s=0.1)
            mode_label = "Wi-Fi" if snap.transport == "wifi" else "USB"
            badge_text = (
                f"◐ Reconnecting {mode_label}…"
                if snap.reconnecting
                else f"● ESP32 live ({mode_label}: {stream.port})"
            )
            st.divider()
            st.markdown(
                f'<div style="background:#1c5b57;border:1px solid #39aa8a;border-radius:10px;'
                f'padding:.55rem .75rem;color:#eef8f1;font-weight:600;margin-bottom:.6rem;">'
                f'{badge_text}</div>',
                unsafe_allow_html=True,
            )
            if st.button("Disconnect ESP32", key="sidebar_disconnect"):
                disconnect_live_stream()
                st.rerun()
        st.divider()
        st.caption("Synthetic-first research dashboard")
    if page == "Analyze":
        render_analyze_page()
    elif page == "Compare":
        render_compare_page()
    else:
        render_history_page()


if __name__ == "__main__":
    main()
