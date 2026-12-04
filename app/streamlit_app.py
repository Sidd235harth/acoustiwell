"""Streamlit dashboard for borewell depth analysis with live ESP32 serial support."""

import html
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
from borewell.multi_test import aggregate_trials, split_drop_segments  # noqa: E402
from borewell.pipeline import analyze_detailed  # noqa: E402

HISTORY_PATH = ROOT / "results" / "history.csv"
COMPARE_PATH = ROOT / "results" / "compare.csv"
RAW_DATA_DIR = ROOT / "data" / "raw"
SYNTHETIC_DATA_DIR = ROOT / "data" / "synthetic"
MODEL_PATH = ROOT / "models" / "rf_detector.joblib"


def analyze_audio(
    audio: np.ndarray,
    sr: int,
    meta: dict,
    default_id: str = "upload",
    detector: str = "threshold",
) -> dict:
    """Analyze audio with the selected pipeline detector and return result, events, and diagnostics."""
    return analyze_detailed(
        audio,
        sr,
        meta,
        detector=detector,
        default_id=default_id,
        model_path=MODEL_PATH if detector == "ml" else None,
    )


def _build_analysis_payload(
    audio: np.ndarray,
    sr: int,
    meta: dict,
    default_id: str,
    saved_path: str | None = None,
    detector: str = "threshold",
) -> dict:
    """Run detailed pipeline analysis and assemble the dashboard payload."""
    detailed = analyze_audio(audio, sr, meta, default_id=default_id, detector=detector)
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
        go.Scatter(x=times, y=amps, mode="lines", name="Waveform", line={"color": "#087f75", "width": 1})
    )
    colors = {"splash": "#e69c3a", "echo": "#2279a5"}
    shown_types: set[str] = set()
    echo_idx = 0
    for event in events or []:
        ev_type = str(event["type"])
        t_s = float(event["t_s"])
        color = colors.get(ev_type, "#758a83")
        if ev_type == "echo":
            echo_idx += 1
            label = f"echo #{echo_idx} ({t_s:.3f}s)"
        else:
            label = f"{ev_type} ({t_s:.3f}s)"
        if ev_type not in shown_types:
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    name="Splash (onset)" if ev_type == "splash" else "Echo (validated)",
                    line={"color": color, "width": 2, "dash": "dash"},
                )
            )
            shown_types.add(ev_type)
        fig.add_vline(
            x=t_s,
            line_dash="dash",
            line_color=color,
            annotation_text=label,
            annotation_position="top",
        )
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 34 if events else 25, "b": 10},
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        font={"color": "#315452"},
        showlegend=bool(events),
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    return fig


def apply_theme() -> None:
    """Apply the dashboard's color palette and compact card styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
        :root { --ink: #173b3b; --muted: #5a7470; --teal: #087f75; --mint: #dff3e9; --sand: #f8f6ef; --line: #dce7e0; }
        .stApp { background: #f5f7f3; color: var(--ink); }
        h1, h2, h3 { font-family: 'Manrope', sans-serif; color: var(--ink); letter-spacing: -0.035em; }
        p, label, [data-testid="stMarkdownContainer"] { font-family: 'DM Sans', sans-serif; }
        [data-testid="stSidebar"] { background: #123d3c; }
        [data-testid="stSidebar"] * { color: #eef8f1 !important; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .45rem .7rem; border-radius: 10px; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,0.08); }
        .hero { padding: 1.85rem 2.1rem; border-radius: 22px; color: #f5fff8;
          background: radial-gradient(circle at 85% 15%, #39aa8a 0, transparent 28%), linear-gradient(120deg,#123d3c,#17695f 62%,#228777);
          margin: .3rem 0 1.25rem; box-shadow: 0 14px 35px #123d3c20; }
        .hero h1 { color: white; font-size: clamp(1.9rem,3.8vw,3rem); margin: .2rem 0 .4rem; }
        .hero p { color: #d6eee4; max-width: 720px; margin-bottom: 0; font-size: 1.02rem; }
        .eyebrow { text-transform: uppercase; font-size: .74rem; letter-spacing: .15em; font-weight: 700; color: #a9e0c8; }
        .section-label { color: var(--muted); text-transform: uppercase; font-size: .75rem; letter-spacing: .13em; font-weight: 700; margin-bottom: .15rem; }
        .guide-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: .65rem; margin: .45rem 0 1rem; }
        .guide-card { background: white; border: 1px solid var(--line); border-radius: 14px; padding: .7rem .85rem; box-shadow: 0 3px 12px #123d3c06; }
        .guide-step { font-size: .7rem; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; color: var(--teal); }
        .guide-title { font-family: 'Manrope', sans-serif; font-weight: 700; font-size: .92rem; color: var(--ink); margin: .12rem 0; }
        .guide-desc { font-size: .8rem; color: var(--muted); line-height: 1.32; }
        .meta-pills { display: flex; flex-wrap: wrap; gap: .45rem; margin: .35rem 0 .8rem; }
        .meta-pill { background: #e9f3ee; color: #174947; border: 1px solid #cde0d7; border-radius: 999px;
          padding: .22rem .68rem; font-size: .78rem; font-weight: 600; }
        .meta-pill b { color: #0c2f2e; font-weight: 700; }
        .sidebar-box { background: rgba(255,255,255,0.07); border: 1px solid rgba(169,224,200,0.22);
          border-radius: 12px; padding: .65rem .78rem; margin-top: .45rem; font-size: .8rem; line-height: 1.45; }
        .sidebar-box-title { font-size: .7rem; text-transform: uppercase; letter-spacing: .12em; font-weight: 700;
          color: #a9e0c8 !important; margin-bottom: .35rem; }
        div[data-testid="stMetric"] { background: white; border: 1px solid #e5ece5; padding: .95rem 1.05rem; border-radius: 16px; box-shadow: 0 5px 18px #123d3c08; }
        div[data-testid="stMetricLabel"] p { color: #5a7470; font-weight: 600; }
        div[data-testid="stMetricValue"] { color: #087f75; font-family: 'Manrope',sans-serif; }
        .stButton > button { border-radius: 11px; border: 0; background: #087f75; color: white; font-weight: 700; padding: .55rem 1rem; }
        .stButton > button:hover { background: #06675f; color: white; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_guide_cards(items: list[tuple[str, str, str]]) -> None:
    """Render a compact horizontal row of step/section orientation cards."""
    cards_html = "".join(
        f'<div class="guide-card">'
        f'<div class="guide-step">{html.escape(step)}</div>'
        f'<div class="guide-title">{html.escape(title)}</div>'
        f'<div class="guide-desc">{html.escape(desc)}</div>'
        f'</div>'
        for step, title, desc in items
    )
    st.markdown(f'<div class="guide-grid">{cards_html}</div>', unsafe_allow_html=True)


def _render_meta_pills(meta: dict, result: dict | None = None) -> None:
    """Render a scannable pill strip summarizing recording metadata and true depth."""
    pairs: list[tuple[str, str]] = []
    if meta.get("source"):
        pairs.append(("Source", str(meta["source"])))
    if meta.get("location"):
        pairs.append(("Location", str(meta["location"])))
    if meta.get("noise_condition"):
        pairs.append(("Noise", str(meta["noise_condition"])))
    temp = meta.get("temp_c")
    pairs.append(("Temp", f"{temp} °C" if temp is not None else "Missing (20 °C fallback)"))
    true_d = meta.get("true_depth_m")
    pairs.append(("True depth", f"{float(true_d):.2f} m" if true_d is not None else "Unknown"))
    if result is not None and result.get("depth_m") is not None and true_d is not None and float(true_d) > 0:
        err_pct = abs(float(result["depth_m"]) - float(true_d)) / float(true_d) * 100.0
        pairs.append(("Error", f"{err_pct:.2f}%"))
    pills_html = "".join(
        f'<span class="meta-pill"><b>{html.escape(k)}:</b> {html.escape(v)}</span>' for k, v in pairs
    )
    st.markdown(f'<div class="meta-pills">{pills_html}</div>', unsafe_allow_html=True)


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


def _append_multi_test_trials(trials: list[dict]) -> None:
    """Append one or more drop trial dicts into the current multi-test session."""
    existing: list[dict] = list(st.session_state.get("multi_test_trials", []))
    existing.extend(trials)
    st.session_state["multi_test_trials"] = existing


def _finalize_live_audio(
    audio_int16: np.ndarray,
    live_temp_c: float | None,
    manual_temp_c: float | None,
    true_depth_input: float,
    location: str,
    noise_condition: str,
    notes: str,
    transport: str = "wifi",
    detector: str = "threshold",
    auto_split_drops: bool = True,
    auto_add_multi: bool = True,
) -> dict:
    """Save captured live audio + metadata to data/raw, analyze drop(s), and update multi-test."""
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

    full_payload = _build_analysis_payload(
        audio_f32, SR, meta, default_id=meta["id"], saved_path=saved_label, detector=detector
    )
    full_flags = set(full_payload["result"]["flags"])

    segments = split_drop_segments(audio_f32, SR) if auto_split_drops else [(0.0, audio_f32)]
    if len(segments) >= 2:
        drop_trials: list[dict] = []
        merged_events: list[dict] = []
        best_payload: dict | None = None
        for idx, (offset_s, seg_audio) in enumerate(segments, start=1):
            seg_meta = {**meta, "id": f"{meta['id']}_drop{idx}"}
            seg_detailed = analyze_audio(seg_audio, SR, seg_meta, default_id=seg_meta["id"], detector=detector)
            drop_trials.append(
                {
                    "label": f"{meta['id']} · Drop #{idx} (@ {offset_s:.1f}s)",
                    "result": seg_detailed["result"],
                }
            )
            for ev in seg_detailed["events"]:
                merged_events.append({**ev, "t_s": round(float(ev["t_s"]) + offset_s, 6)})
            if best_payload is None or (
                seg_detailed["result"]["depth_m"] is not None
                and (
                    best_payload["result"]["depth_m"] is None
                    or seg_detailed["result"]["confidence"] > best_payload["result"]["confidence"]
                )
            ):
                best_payload = {
                    "audio": audio_f32,
                    "sr": SR,
                    "meta": meta,
                    "result": {**seg_detailed["result"], "id": f"{meta['id']} ({len(segments)} drops)"},
                    "events": merged_events,
                    "diagnostics": seg_detailed["diagnostics"],
                    "saved_path": saved_label,
                }
        assert best_payload is not None
        if best_payload["result"]["depth_m"] is not None:
            if auto_add_multi:
                _append_multi_test_trials(drop_trials)
            best_payload["events"] = merged_events
            return best_payload

    if auto_add_multi and not ("no_echo" in full_flags and "low_snr" in full_flags):
        _append_multi_test_trials([{"label": meta["id"], "result": full_payload["result"]}])
    return full_payload


@st.fragment(run_every=0.5)
def render_live_telemetry_fragment(
    manual_temp_c: float | None,
    true_depth_input: float,
    location: str,
    noise_condition: str,
    notes: str,
    detector: str = "threshold",
    auto_split_drops: bool = True,
    auto_add_multi: bool = True,
) -> None:
    """Continuously poll the connected ESP32 buffer and handle Start/Stop live recording."""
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
            detector=detector,
            auto_split_drops=auto_split_drops,
            auto_add_multi=auto_add_multi,
        )
        st.rerun(scope="app")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Live temperature",
        f"{snap.temp_c:.1f} °C" if snap.temp_c is not None else "Waiting…",
        help="DS18B20 temperature reading used to calculate speed of sound c = 331.3 + 0.606 × T.",
    )
    c2.metric(
        "Live level",
        f"{snap.rms_dbfs:.1f} dBFS" if snap.buffered_s > 0 else "—",
        help="Quiet room baseline is typically around -70 to -80 dBFS.",
    )
    c3.metric(
        "Peak sample",
        f"{snap.peak} / 32767",
        help="Keep peak under 32,000 during drops to avoid clipping distortion.",
    )
    rate_label = "Reconnecting…" if snap.reconnecting else (
        f"{snap.sample_rate_hz:,.0f} Hz" if snap.sample_rate_hz > 0 else "Connecting…"
    )
    c4.metric("Stream rate", rate_label, help="Expected audio rate from ESP32 INMP441 is ~16,000 Hz.")

    if snap.peak >= 32000:
        st.warning("Clipping detected on live input (peak >= 32000).")

    st.plotly_chart(
        build_waveform_figure(snap.preview_audio, SR, height=230, max_bins=800),
        width="stretch",
        key="live_preview_chart",
    )

    if snap.capture_active:
        st.info(
            f"● **Recording live ({snap.capture_progress_s:.1f} s)** — Drop your stone(s) whenever ready, "
            "then click **Stop & Analyze** (no 10 s limit)."
        )
        stop_col, cancel_col = st.columns(2)
        with stop_col:
            if st.button(
                "⏹ Stop & Analyze",
                type="primary",
                key="stop_live_capture",
                help="Saves the recording to data/raw/, splits drops if enabled, and estimates depth below.",
            ):
                recorded = stream.stop_capture()
                if recorded.size < SR // 2:
                    st.warning("Recording was shorter than 0.5 s. Click Start Recording and wait around the drop.")
                else:
                    st.session_state["live_analysis_payload"] = _finalize_live_audio(
                        recorded,
                        snap.temp_c,
                        manual_temp_c,
                        true_depth_input,
                        location,
                        noise_condition,
                        notes,
                        transport=snap.transport,
                        detector=detector,
                        auto_split_drops=auto_split_drops,
                        auto_add_multi=auto_add_multi,
                    )
                    st.rerun(scope="app")
        with cancel_col:
            if st.button("Cancel recording", key="cancel_live_capture"):
                stream.cancel_capture()
                st.rerun()
    else:
        act_left, act_right = st.columns(2)
        with act_left:
            if st.button(
                "▶ Start Recording",
                type="primary",
                key="start_live_capture",
                help="Start recording with no 10 s limit. Great for capturing 3–4 stone drops in one run.",
            ):
                stream.start_capture(None)
                st.rerun()
        with act_right:
            can_snapshot = snap.buffered_s >= 3.0
            snap_s = min(10.0, snap.buffered_s)
            if st.button(
                "Analyze Recent Buffer",
                disabled=not can_snapshot,
                key="snapshot_live_buffer",
                help="Immediately analyzes the last ~10 seconds already in the live rolling buffer.",
            ):
                buffered = stream.snapshot_last(snap_s)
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
                        detector=detector,
                        auto_split_drops=auto_split_drops,
                        auto_add_multi=auto_add_multi,
                    )
                    st.rerun(scope="app")
        if not can_snapshot:
            st.caption(f"Rolling buffer filling ({snap.buffered_s:.1f} / 3.0 s minimum for quick snapshot)…")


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
            help="HTTP stream endpoint served by firmware/esp32_wifi/esp32_wifi.ino.",
        )
    auto_reconnect = st.checkbox(
        "Auto-reconnect on Wi-Fi drop",
        value=True,
        disabled=is_connected,
        key="wifi_auto_reconnect",
    )
    with check_col:
        if st.button(
            "Check AP",
            disabled=is_connected,
            key="check_wifi_ap",
            help="Pings /status on the ESP32 AP before starting the live audio stream.",
        ):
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


def render_live_esp32_source(detector: str = "threshold") -> dict | None:
    """Render live ESP32 connection controls (Wi-Fi AP or USB serial) and return captured analysis."""
    active_stream: BasePacketStream | None = st.session_state.get("live_stream")
    is_connected = active_stream is not None and active_stream.is_running
    default_transport = 1 if is_connected and getattr(active_stream, "transport", None) == "serial" else 0

    with st.container(border=True):
        st.markdown('<div class="section-label">Step 1 · Sensor Connection & Capture</div>', unsafe_allow_html=True)
        st.markdown("### Live ESP32 stream")
        st.caption("Receive live INMP441 audio and DS18B20 temperature wirelessly over Wi-Fi (or via USB serial).")

        transport = st.radio(
            "Connection",
            ["Wi-Fi (Wireless)", "USB Serial"],
            index=default_transport,
            horizontal=True,
            disabled=is_connected,
            key="esp32_transport",
            help="Use Wi-Fi when the ESP32 is powered by a power bank; use USB Serial for direct COM-port capture.",
        )

        if transport == "Wi-Fi (Wireless)":
            _render_wifi_controls(active_stream, is_connected)
        else:
            _render_serial_controls(active_stream, is_connected)

        with st.expander("Recording metadata & multi-test settings", expanded=not is_connected):
            s1, s2, s3 = st.columns(3)
            with s1:
                location = st.text_input(
                    "Location",
                    value="live_test",
                    key="live_location",
                    help="Name of the well, tank, or pipe (saved in JSON metadata).",
                )
                noise_condition = st.selectbox(
                    "Noise condition",
                    list(NOISE_CONDITIONS),
                    key="live_noise",
                    help="Ambient background condition at the test site.",
                )
            with s2:
                true_depth_input = float(
                    st.number_input(
                        "True depth (m, 0 = unknown)",
                        min_value=0.0,
                        max_value=300.0,
                        value=0.0,
                        step=0.5,
                        key="live_true_depth",
                        help="Optional tape/rope ground-truth water depth for accuracy checking.",
                    )
                )
                notes = st.text_input("Notes (optional)", value="", key="live_notes")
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
            m1, m2 = st.columns(2)
            with m1:
                auto_add_multi = st.checkbox(
                    "Auto-add each drop to Multi-Test session (3–4 tests)",
                    value=True,
                    key="live_auto_add_multi",
                    help="Automatically adds finished drops to the Multi-drop consensus panel at the bottom.",
                )
            with m2:
                auto_split_drops = st.checkbox(
                    "Auto-split multiple stone drops inside one recording",
                    value=True,
                    key="live_auto_split_drops",
                    help="If you drop 3–4 stones in a single Start → Stop recording, each drop is analyzed separately.",
                )

        manual_temp_c = manual_temp_val if use_manual_temp else None
        if is_connected:
            render_live_telemetry_fragment(
                manual_temp_c=manual_temp_c,
                true_depth_input=true_depth_input,
                location=location,
                noise_condition=noise_condition,
                notes=notes,
                detector=detector,
                auto_split_drops=auto_split_drops,
                auto_add_multi=auto_add_multi,
            )
        else:
            st.info("Click **Connect** to stream live INMP441 audio and DS18B20 temperature from your ESP32.")

    return st.session_state.get("live_analysis_payload")


def render_upload_source(detector: str = "threshold") -> dict | None:
    """Render file upload widgets and return analyzed payload when both files are provided."""
    with st.container(border=True):
        st.markdown('<div class="section-label">Step 1 · File Upload</div>', unsafe_allow_html=True)
        intro, workflow = st.columns([1.35, 1], gap="large")
        with intro:
            st.markdown("### Start with a recording")
            st.caption("Upload a mono 16 kHz WAV recording and its paired metadata JSON. Analysis runs locally.")
            audio_file = st.file_uploader("Audio recording · WAV", type=["wav"], key="audio")
            meta_file = st.file_uploader("Recording details · JSON", type=["json"], key="metadata")
        with workflow:
            st.markdown("### What happens next")
            st.markdown(
                "**01 · Find events**  \nDetect the splash and candidate echoes.\n\n"
                "**02 · Validate & refine**  \nFilter false peaks and refine delay with sub-sample correlation.\n\n"
                "**03 · Estimate depth**  \nApply `d = c × Δt / 2` using the speed of sound at the recorded temperature."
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
        return _build_analysis_payload(
            audio, sample_rate, meta, default_id=Path(audio_file.name).stem, detector=detector
        )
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


def render_project_data_source(detector: str = "threshold") -> dict | None:
    """Allow selecting an existing recording pair from data/raw or data/synthetic."""
    entries = list_project_recordings()
    if not entries:
        st.info("No saved recordings found in `data/raw/` or `data/synthetic/` yet.")
        return None

    raw_count = sum(1 for label, _, _ in entries if label.startswith("raw/"))
    syn_count = len(entries) - raw_count

    with st.container(border=True):
        st.markdown('<div class="section-label">Step 1 · Saved Project Library</div>', unsafe_allow_html=True)
        st.caption(
            f"Browse **{raw_count} real** (`data/raw/`) and **{syn_count} synthetic** (`data/synthetic/`) recordings."
        )
        labels = [label for label, _, _ in entries]
        chosen = st.selectbox("Select a recording from data/", labels, key="project_data_choice")
        _, wav_path, meta_path = entries[labels.index(chosen)]

        try:
            import soundfile as sf

            audio, sample_rate = sf.read(wav_path, dtype="float32")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            _render_meta_pills(meta)
            return _build_analysis_payload(
                audio,
                sample_rate,
                meta,
                default_id=wav_path.stem,
                saved_path=str(wav_path.relative_to(ROOT)),
                detector=detector,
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
    st.markdown('<div class="section-label">Step 2 · Analysis Result</div>', unsafe_allow_html=True)
    st.markdown(f"## {result['id']}")
    if saved_path:
        st.caption(f"Recording file: `{saved_path}`")
    _render_meta_pills(meta, result=result)

    a, b, c, d = st.columns(4)
    a.metric(
        "Estimated depth",
        f"{result['depth_m']:.2f} m" if result["depth_m"] is not None else "No estimate",
        help="Water depth computed from d = c × Δt / 2 when a valid echo (10–120 m) is confirmed.",
    )
    b.metric(
        "Echo delay",
        f"{result['delay_s'] * 1000:.1f} ms" if result["delay_s"] is not None else "—",
        help="Refined round-trip gap Δt between the splash and its first returning echo.",
    )
    c.metric(
        "Confidence",
        f"{result['confidence']:.0%}",
        help="Combined score from correlation quality, repeated echo spacing, SNR, and detector agreement.",
    )
    d.metric(
        "Echoes found",
        result["echo_count"],
        help="Number of validated echoes consistent with k × Δt spacing.",
    )

    if result["flags"]:
        st.warning("Flags: " + " · ".join(flag.replace("_", " ").title() for flag in result["flags"]))
    if diagnostics.get("failure_reason"):
        st.info(f"**Why no estimate was produced:** {diagnostics['failure_reason']}")

    st.audio(np.clip(audio, -1.0, 1.0), sample_rate=sample_rate)

    waveform_tab, event_tab, diag_tab = st.tabs(["Waveform", "Events used", "Diagnostics"])
    with waveform_tab:
        st.caption("Orange dashed line = detected splash; blue dashed lines = validated echoes used for depth.")
        st.plotly_chart(
            build_waveform_figure(audio, sample_rate, events_used, height=350, max_bins=2000),
            width="stretch",
        )
    with event_tab:
        st.caption("Exact splash and echo timestamps + normalized strengths passed to the delay estimator.")
        if events_used:
            st.dataframe(pd.DataFrame(events_used), width="stretch", hide_index=True)
        else:
            st.caption("No events were used for estimation.")
    with diag_tab:
        st.caption("Inspect thresholds, rejected candidates, and exact formula inputs used for this recording.")
        _render_diagnostics_tab(diagnostics)

    left, mid, _ = st.columns([1, 1.3, 2])
    with left:
        if st.button(
            "Save result",
            type="primary",
            key=f"save_result_{result['id']}_{result['detector']}",
            help="Appends this depth result to results/history.csv (visible on the History page).",
        ):
            save_result(result)
            st.success("Saved to analysis history.")
    with mid:
        if st.button(
            "Add to Multi-Test",
            key=f"add_multi_{result['id']}_{result['detector']}",
            help="Adds this drop to the Multi-drop consensus table below (target: 3–4 drops).",
        ):
            _append_multi_test_trials([{"label": result["id"], "result": result}])
            st.rerun()

    temp_label = f"{meta['temp_c']} °C" if meta.get("temp_c") is not None else "20.0 °C (fallback)"
    st.caption(f"Sound speed used: {result['c_mps']:.1f} m/s at {temp_label} · Detector: {result['detector']}")


def render_multi_test_section(target_trials: int = 4) -> None:
    """Display consensus depth and combined confidence across repeated 3–4 drop tests."""
    trials: list[dict] = st.session_state.get("multi_test_trials", [])
    if not trials:
        st.divider()
        with st.container(border=True):
            st.markdown('<div class="section-label">Step 3 · Multi-Drop Confidence Check</div>', unsafe_allow_html=True)
            st.markdown(f"### Repeated test consensus (0 / {target_trials} drops)")
            st.caption(
                "Drop 3–4 stones in one live recording (or click **Add to Multi-Test** on any analyzed recording above) "
                "to cross-check consistency across drops and boost overall confidence."
            )
        return

    st.divider()
    st.markdown('<div class="section-label">Step 3 · Multi-Drop Confidence Check</div>', unsafe_allow_html=True)
    st.markdown(f"## Repeated test consensus ({len(trials)} / {target_trials} drops)")
    st.caption("Cross-checks multiple drops from the same borewell so a single noisy splash does not mislead you.")

    agg = aggregate_trials(trials, target_trials=target_trials)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Consensus depth",
        f"{agg['consensus_depth_m']:.2f} m" if agg["consensus_depth_m"] is not None else "No estimate",
        help="Median depth across agreeing drops.",
    )
    m2.metric(
        "Mean ± Std",
        f"{agg['mean_depth_m']:.2f} ± {agg['std_depth_m']:.2f} m" if agg["mean_depth_m"] is not None else "—",
        help="Average and standard deviation across valid drops.",
    )
    m3.metric(
        "Multi-test confidence",
        f"{agg['multi_confidence']:.0%}",
        help="Increases as more repeated drops agree closely on the same depth.",
    )
    m4.metric(
        "Agreeing drops",
        f"{agg['agreeing_trials']} / {agg['total_trials']}"
        + (f" ({agg['spread_pct']:.1f}% spread)" if agg["spread_pct"] is not None else ""),
        help="How many drops fall within tight agreement around the median depth.",
    )

    if agg["status"] == "consistent":
        st.success(agg["message"])
    elif agg["status"] in {"partial_agreement", "disagree", "single_trial"}:
        st.warning(agg["message"])
    else:
        st.info(agg["message"])

    table_rows = []
    for idx, t in enumerate(trials, start=1):
        res = t["result"]
        table_rows.append(
            {
                "Drop": idx,
                "Recording": t["label"],
                "Depth (m)": round(res["depth_m"], 2) if res["depth_m"] is not None else None,
                "Delay (ms)": round(res["delay_s"] * 1000, 1) if res["delay_s"] is not None else None,
                "Confidence": f"{res['confidence']:.0%}",
                "Echoes": res["echo_count"],
                "Flags": ", ".join(res["flags"]) if res["flags"] else "—",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    b1, b2, _ = st.columns([1, 1.2, 2.5])
    with b1:
        if st.button("Remove last drop", key="remove_last_multi_trial"):
            st.session_state["multi_test_trials"] = trials[:-1]
            st.rerun()
    with b2:
        if st.button("Clear multi-test session", key="clear_multi_trials"):
            st.session_state["multi_test_trials"] = []
            st.rerun()


def render_analyze_page() -> None:
    show_header(
        "Know what’s below.",
        "Stream live from your ESP32 or analyze saved borewell splash-echo recordings.",
        "Borewell acoustics · analysis workspace",
    )
    _render_guide_cards(
        [
            ("Step 1 · Input", "Choose Live, Upload, or data/", "Stream from ESP32 Wi-Fi/USB, upload a WAV+JSON pair, or inspect saved clips."),
            ("Step 2 · Detect", "threshold vs. ml", "threshold uses adaptive DSP energy peaks; ml uses the trained RandomForest detector."),
            ("Step 3 · Inspect", "Waveform & Diagnostics", "Review depth (d = c×Δt/2), echo markers, and rejected peak reasons below."),
            ("Step 4 · Verify", "Multi-Test (3–4 drops)", "Combine repeated drops to confirm repeatable depth and boost confidence."),
        ]
    )
    src_col, det_col = st.columns([2, 1])
    with src_col:
        mode = st.radio(
            "Input source",
            ["Live ESP32", "Upload files", "Project data"],
            horizontal=True,
            key="analyze_source_mode",
            help="Live ESP32 = stream hardware sensor; Upload files = local WAV+JSON; Project data = files in data/.",
        )
    with det_col:
        detector_options = ["threshold", "ml"] if MODEL_PATH.exists() else ["threshold"]
        detector = st.radio(
            "Detector",
            detector_options,
            horizontal=True,
            key="analyze_detector_choice",
            help="threshold = adaptive envelope DSP; ml = trained RandomForest frame classifier + correlation refinement.",
        )
    if mode == "Live ESP32":
        payload = render_live_esp32_source(detector=detector)
    elif mode == "Upload files":
        payload = render_upload_source(detector=detector)
    else:
        payload = render_project_data_source(detector=detector)

    if payload is not None:
        render_analysis_result(payload)
    render_multi_test_section()


def render_compare_page() -> None:
    show_header(
        "Compare performance.",
        "Benchmark threshold vs. ML detectors across noise conditions and depth bands.",
        "Evaluation · results/compare.csv",
    )
    if not COMPARE_PATH.exists():
        st.info("No comparison file yet. Add benchmark results at `results/compare.csv` to explore detector performance.")
        return

    full_data = pd.read_csv(COMPARE_PATH)
    data = full_data.copy()

    f1_col, f2_col = st.columns(2)
    with f1_col:
        if "noise_condition" in data.columns:
            conditions = ["All conditions", *sorted(data["noise_condition"].dropna().unique())]
            selected = st.selectbox("Noise condition", conditions)
            if selected != "All conditions":
                data = data[data["noise_condition"] == selected]
    with f2_col:
        if "depth_band" in data.columns:
            bands = ["All bands", *sorted(data["depth_band"].dropna().unique())]
            selected_band = st.selectbox("Depth band", bands, key="compare_depth_band")
            if selected_band != "All bands":
                data = data[data["depth_band"] == selected_band]

    if "detector" in data.columns and not data.empty:
        k1, k2, k3, k4 = st.columns(4)
        th_df = data[data["detector"] == "threshold"]
        ml_df = data[data["detector"] == "ml"]
        k1.metric(
            "Evaluated clips",
            f"{data['id'].nunique() if 'id' in data.columns else len(data)}",
            help="Unique held-out test recordings matching the selected filters.",
        )
        k2.metric(
            "Threshold within 2%",
            f"{int((th_df['within_2pct'] == 1).sum())} / {len(th_df)}" if "within_2pct" in th_df.columns else "—",
            help="How many threshold estimates stayed within 2% of true depth.",
        )
        k3.metric(
            "ML within 2%",
            f"{int((ml_df['within_2pct'] == 1).sum())} / {len(ml_df)}" if "within_2pct" in ml_df.columns and not ml_df.empty else "—",
            help="How many RandomForest ML estimates stayed within 2% of true depth.",
        )
        mean_th_f1 = f"{th_df['event_f1'].mean():.3f}" if "event_f1" in th_df.columns and not th_df.empty else "—"
        mean_ml_f1 = f"{ml_df['event_f1'].mean():.3f}" if "event_f1" in ml_df.columns and not ml_df.empty else "—"
        k4.metric(
            "Mean event F1 (Th / ML)",
            f"{mean_th_f1} / {mean_ml_f1}",
            help="Event-level F1 score comparing splash/echo timestamp detection.",
        )

    st.markdown("### Detector summary chart")
    numeric_columns = data.select_dtypes(include="number").columns.tolist()
    if "detector" in data.columns and numeric_columns:
        default_idx = numeric_columns.index("event_f1") if "event_f1" in numeric_columns else 0
        metric = st.selectbox("Chart metric", numeric_columns, index=default_idx)
        chart_data = data.groupby("detector", as_index=True)[metric].mean()
        st.bar_chart(chart_data, color="#087f75")

    st.markdown("### Benchmark results table")
    st.caption(
        "Source: `results/compare.csv` · `within_2pct = 1.0` means error ≤ 2%; blank `estimated_depth_m` indicates safe abstention (`no_echo` / `out_of_range`)."
    )
    st.dataframe(data, width="stretch", hide_index=True)


def render_history_page() -> None:
    show_header(
        "Your analysis history.",
        "Saved estimates from the Analyze workspace are stored locally in `results/history.csv`.",
        "Saved work",
    )
    if not HISTORY_PATH.exists():
        st.info("Your saved analyses will appear here.")
        return
    data = pd.read_csv(HISTORY_PATH)
    valid_count = int(data["depth_m"].notna().sum()) if "depth_m" in data.columns else 0
    avg_conf = f"{data['confidence'].mean():.0%}" if "confidence" in data.columns and not data.empty else "—"

    h1, h2, h3 = st.columns(3)
    h1.metric("Saved analyses", len(data))
    h2.metric("Valid depth estimates", valid_count)
    h3.metric("Mean confidence", avg_conf)

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.markdown(f"### {len(data)} saved {'analysis' if len(data) == 1 else 'analyses'}")
        st.caption("Click **Save result** after analyzing a recording on the Analyze page to add rows here.")
    with top_right:
        st.download_button("Download CSV", data.to_csv(index=False), "borewell_history.csv", "text/csv")
    st.dataframe(data, width="stretch", hide_index=True)


def _count_saved_history() -> int:
    """Count rows currently saved in local history CSV."""
    if not HISTORY_PATH.exists():
        return 0
    try:
        return len(pd.read_csv(HISTORY_PATH))
    except (OSError, ValueError, pd.errors.EmptyDataError):
        return 0


def main() -> None:
    st.set_page_config(page_title="Borewell · Depth analysis", page_icon="💧", layout="wide")
    apply_theme()
    with st.sidebar:
        st.markdown("## 💧 Borewell")
        st.caption("Acoustic depth analysis")
        page = st.radio("Workspace", ["Analyze", "Compare", "History"], label_visibility="collapsed")

        st.markdown(
            """
            <div class="sidebar-box">
              <div class="sidebar-box-title">Where everything is</div>
              <b>Analyze</b> — Live ESP32 stream, file upload, <code>data/</code> browser, waveform, diagnostics &amp; Multi-Test.<br>
              <b>Compare</b> — Threshold vs. ML benchmark accuracy &amp; F1.<br>
              <b>History</b> — Saved measurements &amp; CSV export.
            </div>
            """,
            unsafe_allow_html=True,
        )

        stream: BasePacketStream | None = st.session_state.get("live_stream")
        multi_count = len(st.session_state.get("multi_test_trials", []))
        saved_count = _count_saved_history()
        link_state = "Standby (not connected)"

        if stream is not None and stream.is_running:
            snap = stream.snapshot(preview_s=0.1)
            mode_label = "Wi-Fi" if snap.transport == "wifi" else "USB"
            link_state = f"Reconnecting ({mode_label})" if snap.reconnecting else f"Live ({mode_label}: {stream.port})"
            badge_text = (
                f"◐ Reconnecting {mode_label}…"
                if snap.reconnecting
                else f"● ESP32 live ({mode_label}: {stream.port})"
            )
            st.divider()
            st.markdown(
                f'<div style="background:#1c5b57;border:1px solid #39aa8a;border-radius:10px;'
                f'padding:.55rem .75rem;color:#eef8f1;font-weight:600;margin-bottom:.6rem;">'
                f'{html.escape(badge_text)}</div>',
                unsafe_allow_html=True,
            )
            if st.button("Disconnect ESP32", key="sidebar_disconnect"):
                disconnect_live_stream()
                st.rerun()

        st.markdown(
            f'<div class="sidebar-box">'
            f'<div class="sidebar-box-title">Session status</div>'
            f'<b>ESP32:</b> {html.escape(link_state)}<br>'
            f'<b>Multi-Test:</b> {multi_count} / 4 drops<br>'
            f'<b>Saved runs:</b> {saved_count}'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption("Synthetic & field acoustic dashboard · Echo-based (10–120 m)")
    if page == "Analyze":
        render_analyze_page()
    elif page == "Compare":
        render_compare_page()
    else:
        render_history_page()


if __name__ == "__main__":
    main()
