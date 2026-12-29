"""Streamlit dashboard for borewell depth analysis with live ESP32 serial support."""

import html
import json
import sys
import time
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
from borewell.pipeline import analyze_detailed, detect_acoustic_tap_and_splash  # noqa: E402
from borewell.detect_threshold import detect_events_with_info as detect_threshold_with_info  # noqa: E402

HISTORY_PATH = ROOT / "results" / "history.csv"
COMPARE_PATH = ROOT / "results" / "compare.csv"
RAW_DATA_DIR = ROOT / "data" / "raw"
DEMO_DATA_DIR = ROOT / "data" / "demo"
REAL_SPLASH_55_DIR = ROOT / "data" / "real_splash_55"
REAL_SPLASH_DATA_DIR = ROOT / "data" / "real_splash_well"
FIELD_RICH_DATA_DIR = ROOT / "data" / "field_rich"
DISTURBED_DATA_DIR = ROOT / "data" / "disturbed"
SCENARIO_DATA_DIR = ROOT / "data" / "scenarios"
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
        :root { --ink: #153c3a; --muted: #526e68; --teal: #087f75; --mint: #e2f3eb; --sand: #f8f7f1; --line: #d7e5dd; --gold: #e9b45f; }
        @keyframes rise-in { from { opacity: 0; transform: translateY(9px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes soft-glow { 0%, 100% { box-shadow: 0 14px 35px #123d3c20; } 50% { box-shadow: 0 16px 40px #087f7528; } }
        .stApp { background: radial-gradient(ellipse at 10% 0%, #eaf5ed 0, transparent 36%), linear-gradient(180deg, #f8f8f3 0%, #f1f6f1 100%); color: var(--ink); font-family: 'DM Sans', 'Segoe UI', Arial, sans-serif; font-size: 19px; }
        [data-testid="stAppViewContainer"] .main p,
        [data-testid="stAppViewContainer"] .main li { font-size: 1.16rem; line-height: 1.58; color: #294b48; }
        [data-testid="stAppViewContainer"] .main [data-testid="stCaptionContainer"] { font-size: 1.08rem; line-height: 1.5; color: #496661; }
        [data-testid="stAppViewContainer"] .main label,
        [data-testid="stAppViewContainer"] .main input,
        [data-testid="stAppViewContainer"] .main textarea,
        [data-testid="stAppViewContainer"] .main [data-baseweb="select"],
        [data-testid="stAppViewContainer"] .main div[data-testid="stRadio"] label { font-size: 1.18rem; }
        h1, h2, h3 { font-family: 'Manrope', sans-serif; color: var(--ink); letter-spacing: -0.035em; }
        p, label, [data-testid="stMarkdownContainer"] { font-family: 'DM Sans', 'Segoe UI', Arial, sans-serif; }
        [data-testid="stSidebar"] { background: linear-gradient(165deg, #103a39 0%, #14574f 58%, #17413e 100%); box-shadow: 5px 0 24px #123d3c12; }
        [data-testid="stSidebar"] * { color: #eef8f1 !important; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: .45rem .7rem; border-radius: 10px; }
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,0.08); }
        .hero { position: relative; overflow: hidden; padding: 2rem 2.2rem; border: 1px solid #ffffff22; border-radius: 24px; color: #f5fff8;
          background: radial-gradient(circle at 88% 8%, #e9b45f66 0, transparent 22%), radial-gradient(circle at 78% 110%, #42b394 0, transparent 36%), linear-gradient(120deg,#103b3b,#155b54 58%,#147d6c);
          margin: .3rem 0 1.25rem; box-shadow: 0 16px 38px #123d3c24; animation: rise-in .55s ease-out both, soft-glow 8s ease-in-out 1s infinite; }
        .hero h1 { color: white; font-size: clamp(2.4rem,4.3vw,3.6rem); margin: .2rem 0 .5rem; }
        .hero p { color: #e1f4eb; max-width: 820px; margin-bottom: 0; font-size: 1.25rem; line-height: 1.55; }
        .eyebrow { text-transform: uppercase; font-size: .92rem; letter-spacing: .13em; font-weight: 700; color: #bcebd6; }
        .section-label { color: #45635e; text-transform: uppercase; font-size: .94rem; letter-spacing: .1em; font-weight: 750; margin-bottom: .2rem; }
        .guide-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: .65rem; margin: .45rem 0 1rem; }
        .guide-card { position: relative; overflow: hidden; background: linear-gradient(145deg, #ffffff 0%, #fbfdfa 100%); border: 1px solid var(--line); border-radius: 16px; padding: .85rem 1rem .9rem; box-shadow: 0 5px 16px #123d3c08; transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease; animation: rise-in .45s ease-out both; }
        .guide-card::before { content: ''; position: absolute; inset: 0 0 auto; height: 3px; background: linear-gradient(90deg, var(--teal), #70c8a6, var(--gold)); }
        .guide-card:nth-child(2) { animation-delay: .07s; }
        .guide-card:nth-child(3) { animation-delay: .14s; }
        .guide-card:hover { transform: translateY(-3px); border-color: #91cdb9; box-shadow: 0 12px 27px #123d3c16; }
        .guide-step { font-size: 1.04rem; font-weight: 800; letter-spacing: .04em; text-transform: uppercase; color: #06675f; }
        .guide-title { font-family: 'Manrope', sans-serif; font-weight: 700; font-size: 1.2rem; color: var(--ink); margin: .25rem 0; }
        .guide-desc { font-size: 1.1rem; color: #496661; line-height: 1.5; }
        .meta-pills { display: flex; flex-wrap: wrap; gap: .45rem; margin: .35rem 0 .8rem; }
        .meta-pill { background: linear-gradient(135deg, #eef8f2, #e4f2eb); color: #174947; border: 1px solid #cde0d7; border-radius: 999px;
          padding: .24rem .72rem; font-size: .88rem; font-weight: 600; }
        .meta-pill b { color: #0c2f2e; font-weight: 700; }
        .sidebar-box { background: rgba(255,255,255,0.07); border: 1px solid rgba(169,224,200,0.22);
          border-radius: 12px; padding: .7rem .82rem; margin-top: .45rem; font-size: 1rem; line-height: 1.5; }
        .sidebar-box-title { font-size: .9rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 700;
          color: #a9e0c8 !important; margin-bottom: .35rem; }
        div[data-testid="stMetric"] { background: linear-gradient(145deg, #ffffff 0%, #f7fbf8 100%); border: 1px solid #dce9e1; border-top: 3px solid #75bda2; padding: .95rem 1.05rem; border-radius: 16px; box-shadow: 0 5px 18px #123d3c08; transition: transform .18s ease, box-shadow .18s ease; }
        div[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 9px 24px #123d3c12; }
        div[data-testid="stMetricLabel"] p { color: #5a7470; font-size: 1.02rem; font-weight: 600; }
        div[data-testid="stMetricValue"] { color: #087f75; font-family: 'Manrope',sans-serif; font-size: 2rem; font-weight: 800; }
        div[data-testid="stVerticalBlockBorderWrapper"] { border-color: #dce9e1 !important; border-radius: 18px !important; box-shadow: 0 8px 24px #123d3c08; }
        .stButton > button { border-radius: 11px; border: 0; background: #087f75; color: white; font-size: 1.16rem; font-weight: 700; padding: .75rem 1.15rem; transition: transform .16s ease, box-shadow .16s ease, background .16s ease; }
        .stButton > button:hover { background: #06675f; color: white; transform: translateY(-2px); box-shadow: 0 7px 16px #087f7533; }
        .stButton > button:active { transform: translateY(0) scale(.98); }
        [data-testid="stFileUploaderDropzone"] { border: 1.5px dashed #8fb8a7; border-radius: 15px; background: linear-gradient(145deg, #ffffff, #f5faf6); transition: border-color .18s ease, background .18s ease, box-shadow .18s ease; }
        [data-testid="stFileUploaderDropzone"]:hover { border-color: var(--teal); background: #eff9f3; box-shadow: 0 6px 18px #087f7515; }
        div[data-testid="stRadio"] label { border-radius: 11px; transition: color .16s ease, background .16s ease; }
        div[data-testid="stRadio"] label:hover { background: #e8f4ed; }
        [data-testid="stAlert"] { border-radius: 14px; border: 1px solid #d9e8de; box-shadow: 0 4px 14px #123d3c08; }
        [data-testid="stTabs"] button { transition: color .16s ease, background .16s ease; }
        [data-testid="stTabs"] button[aria-selected="true"] { color: var(--teal); font-weight: 700; }
        @media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; scroll-behavior: auto !important; transition-duration: .01ms !important; } }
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
    pairs.append(("True depth", format_depth_m(float(true_d)) if true_d is not None else "Unknown"))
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


def _splash_detected_after_release(
    captured_i16: np.ndarray,
    release_sample: int,
    guard_s: float = 0.10,
    echo_tail_s: float = 0.65,
) -> float | None:
    """Return splash timestamp (s) once a clear post-release splash + echo tail are captured."""
    guard_i = release_sample + int(round(guard_s * SR))
    if captured_i16.size <= guard_i + int(round((0.075 + echo_tail_s) * SR)):
        return None
    audio = np.clip(captured_i16.astype(np.float32) / 32768.0, -1.0, 1.0)
    pre = audio[:max(1, release_sample)]
    if pre.size >= int(0.10 * SR):
        frame = int(0.05 * SR)
        usable = (pre.size // frame) * frame
        pre_rms = float(np.percentile(np.sqrt(np.mean(pre[:usable].reshape(-1, frame) ** 2, axis=1)), 25))
    else:
        pre_rms = 0.005
    seg = audio[guard_i:]
    if float(np.max(np.abs(seg))) < max(0.025, 3.5 * pre_rms):
        return None
    events, _ = detect_threshold_with_info(seg, SR)
    splash = next((event for event in events if event.type == "splash"), None)
    if splash is None:
        return None
    if seg.size / SR - splash.t_s < echo_tail_s:
        return None
    return float(guard_i / SR + splash.t_s)


def _tap_splash_detected_after_arm(
    captured_i16: np.ndarray,
    guard_s: float = 0.45,
    echo_tail_s: float = 0.60,
) -> tuple[float, float] | None:
    """Return (tap_t_s, splash_t_s) once tap, splash, and tail are all captured."""
    if captured_i16.size <= int(round((guard_s + 0.175 + echo_tail_s) * SR)):
        return None
    audio = np.clip(captured_i16.astype(np.float32) / 32768.0, -1.0, 1.0)
    pair = detect_acoustic_tap_and_splash(audio, SR, min_t_s=guard_s)
    if pair is None:
        return None
    tap_t_s, splash_t_s = pair
    if audio.size / SR - splash_t_s < echo_tail_s:
        return None
    return tap_t_s, splash_t_s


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
    drop_release_t_s: float | None = None,
    release_mode: str | None = None,
) -> dict:
    """Save captured live audio + metadata to data/raw, analyze drop(s), and update multi-test."""
    used_temp = live_temp_c if live_temp_c is not None else manual_temp_c
    audio_f32 = np.clip(audio_int16.astype(np.float32) / 32768.0, -1.0, 1.0)
    if drop_release_t_s is None and release_mode == "acoustic_tap":
        pair = detect_acoustic_tap_and_splash(audio_f32, SR)
        if pair is not None:
            drop_release_t_s = pair[0]
    note_parts = [f"transport={transport}"]
    if notes.strip():
        note_parts.append(notes.strip())
    if live_temp_c is None and manual_temp_c is not None:
        note_parts.append(f"manual_temp_c={manual_temp_c:.1f}")
    elif live_temp_c is None:
        note_parts.append("temp_sensor=missing")
    if release_mode:
        note_parts.append(f"release_mode={release_mode}")
    if drop_release_t_s is not None:
        note_parts.append(f"drop_release_t_s={drop_release_t_s:.4f}")
    true_depth_m = float(true_depth_input) if true_depth_input > 0 else None
    extra_meta: dict[str, object] = {}
    if release_mode:
        extra_meta["release_mode"] = release_mode
    if drop_release_t_s is not None:
        extra_meta["drop_release_t_s"] = round(float(drop_release_t_s), 6)
    wav_path, _, meta = save_recording_pair(
        RAW_DATA_DIR,
        audio_int16,
        temp_c=used_temp,
        true_depth_m=true_depth_m,
        location=location or "live_capture",
        noise_condition=noise_condition,
        notes="; ".join(note_parts),
        extra_meta=extra_meta or None,
    )
    try:
        saved_label = str(wav_path.relative_to(ROOT))
    except ValueError:
        saved_label = str(wav_path)

    full_payload = _build_analysis_payload(
        audio_f32, SR, meta, default_id=meta["id"], saved_path=saved_label, detector=detector
    )
    full_flags = set(full_payload["result"]["flags"])

    should_split = auto_split_drops and drop_release_t_s is None
    segments = split_drop_segments(audio_f32, SR) if should_split else [(0.0, audio_f32)]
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


@st.fragment(run_every=0.25)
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
    """Continuously poll the connected ESP32 buffer and handle demo-safe Armed Drop Test."""
    stream: BasePacketStream | None = st.session_state.get("live_stream")
    if stream is None:
        return

    snap = stream.snapshot(preview_s=4.0, meter_s=0.5)
    if snap.error:
        st.error(f"ESP32 {snap.transport} connection lost: {snap.error}")
        disconnect_live_stream()
        return

    if snap.reconnecting:
        st.warning(
            f"Wi-Fi signal interrupted on `{snap.port}` — attempting automatic reconnect… "
            "Wait until Stream rate returns to ~16,000 Hz before dropping (or use USB Serial for zero Wi-Fi lag)."
        )

    acoustic_tap_mode = False

    if snap.capture_active:
        countdown_at = st.session_state.get("drop_countdown_at")
        if countdown_at is not None and time.monotonic() >= float(countdown_at) and stream.release_time_s() is None:
            stream.mark_release()
            st.session_state.pop("drop_countdown_at", None)

        captured_i16, release_sample = stream.capture_snapshot()
        if acoustic_tap_mode and release_sample is None:
            tap_pair = _tap_splash_detected_after_arm(captured_i16)
            if tap_pair is not None:
                tap_t_s, splash_t = tap_pair
                recorded = stream.stop_capture()
                st.session_state.pop("drop_countdown_at", None)
                if recorded.size >= SR // 2:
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
                        auto_split_drops=False,
                        auto_add_multi=auto_add_multi,
                        drop_release_t_s=tap_t_s,
                        release_mode="acoustic_tap",
                    )
                    st.session_state["live_auto_stop_note"] = (
                        f"Rim-tap detected at {tap_t_s:.2f} s → splash at {splash_t:.2f} s "
                        f"(Δt = {(splash_t - tap_t_s) * 1000:.0f} ms)."
                    )
                    st.rerun(scope="app")

        if release_sample is not None:
            splash_t = _splash_detected_after_release(captured_i16, release_sample)
            if splash_t is not None:
                release_t_s = release_sample / SR
                recorded = stream.stop_capture()
                st.session_state.pop("drop_countdown_at", None)
                if recorded.size >= SR // 2:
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
                        auto_split_drops=False,
                        auto_add_multi=auto_add_multi,
                        drop_release_t_s=release_t_s,
                    )
                    st.session_state["live_auto_stop_note"] = (
                        f"Splash peak detected at {splash_t:.2f} s "
                        f"(Δt = {(splash_t - release_t_s) * 1000:.0f} ms from release)."
                    )
                    st.rerun(scope="app")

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

    peak_frac = float(np.clip(snap.peak / 32767.0, 0.0, 1.0))
    st.progress(peak_frac, text=f"Live Audio Peak Indicator: {peak_frac:.0%} ({snap.peak} / 32767)")
    if snap.peak >= 32000:
        st.warning("Clipping detected on live input (peak >= 32000).")

    st.plotly_chart(
        build_waveform_figure(snap.preview_audio, SR, height=230, max_bins=800),
        width="stretch",
        key="live_preview_chart",
    )

    if snap.capture_active:
        release_t_s = stream.release_time_s()
        countdown_at = st.session_state.get("drop_countdown_at")
        if countdown_at is not None and release_t_s is None:
            countdown_s = max(0, int(np.ceil(float(countdown_at) - time.monotonic())))
            prompt_title = f"GET READY — {countdown_s}"
            prompt_detail = "Hold stone still above opening. Timer starts automatically at DROP NOW!"
            prompt_color = "#165d72"
            prompt_bg = "#e8f6fb"
        elif release_t_s is not None:
            elapsed_drop = max(0.0, snap.capture_progress_s - release_t_s)
            prompt_title = f"DROP TIMER RUNNING · {elapsed_drop:.2f} s"
            prompt_detail = "Waiting for the splash spike on INMP441… Depth calculates automatically."
            prompt_color = "#8f1738"
            prompt_bg = "#fff0f3"
        else:
            prompt_title = "GET READY"
            prompt_detail = "When the countdown reaches zero, drop the stone. The timer starts automatically and the splash is analyzed."
            prompt_color = "#087f75"
            prompt_bg = "#eaf7f2"
        st.markdown(
            f"""<div style="text-align:center; padding:22px 16px; margin:10px 0 18px;
            border:3px solid {prompt_color}; border-radius:18px; background:{prompt_bg};">
            <div style="font-size:clamp(2.0rem, 5.5vw, 3.8rem); line-height:1.08; font-weight:900;
            letter-spacing:.03em; color:{prompt_color};">{prompt_title}</div>
            <div style="font-size:1.12rem; margin-top:10px; color:#263746;">{prompt_detail}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.caption(f"Armed buffer · {snap.capture_progress_s:.1f} s")
        st.caption("The recording will stop and calculate the result when the splash is detected.")
    else:
        st.info("Press the button once, wait for the 2 second countdown, then drop the stone when prompted.")
        if st.button(
            "🪨 Drop Stone · 2s Countdown",
            type="primary",
            key="start_live_capture",
            disabled=snap.reconnecting,
            help="Starts recording and a 2 second countdown. Drop the stone at zero; splash detection analyzes it automatically.",
        ):
            stream.start_capture(None)
            st.session_state["drop_countdown_at"] = time.monotonic() + 2.0
            st.rerun()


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
        st.caption("Bucket demo: live INMP441 audio and DS18B20 temperature. Capture a stone splash, then stop to calculate depth.")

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
                        "True depth (cm, 0 = unknown)",
                        min_value=0.0,
                        value=0.0,
                        step=1.0,
                        key="live_true_depth",
                        help="Optional tape/rope ground-truth water depth for accuracy checking.",
                    ) / 100.0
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
    """Render WAV upload with optional metadata JSON and return the analysis payload."""
    with st.container(border=True):
        st.markdown('<div class="section-label">Step 1 · File Upload</div>', unsafe_allow_html=True)
        st.markdown("### 🎧 Upload a recording")
        st.caption("Choose a mono WAV. You can analyze it without a metadata file.")
        audio_file = st.file_uploader("📁 Choose WAV recording", type=["wav"], key="audio")
        meta_file = st.file_uploader("🧾 Add metadata JSON (optional)", type=["json"], key="metadata")
        if meta_file is None:
            with st.expander("🌡️ Recording details", expanded=False):
                upload_temp_c = st.number_input(
                    "Temperature when recorded (°C)",
                    min_value=-20.0,
                    max_value=60.0,
                    value=20.0,
                    step=0.5,
                    key="upload_temp_c",
                    help="Used to calculate the speed of sound. Enter the recording location's temperature if known.",
                )
                upload_source = st.selectbox(
                    "Recording source",
                    options=["real", "synthetic"],
                    key="upload_source",
                    help="Choose synthetic if this WAV was generated for testing.",
                )
        st.caption("Use a clear 16 kHz recording. The app can estimate from an echo or from a marked release and detected splash.")

    if audio_file is None:
        st.info("Upload a WAV recording to see your analysis here. You can add its metadata JSON if available.")
        return None

    try:
        import soundfile as sf

        audio, sample_rate = sf.read(audio_file, dtype="float32")
        if meta_file is not None:
            meta = json.loads(meta_file.getvalue())
            if not isinstance(meta, dict):
                raise ValueError("Metadata JSON must contain an object.")
        else:
            meta = {
                "id": Path(audio_file.name).stem,
                "wav": audio_file.name,
                "sample_rate": sample_rate,
                "temp_c": upload_temp_c,
                "source": upload_source,
                "notes": "Metadata entered during WAV-only upload.",
            }
        return _build_analysis_payload(
            audio, sample_rate, meta, default_id=Path(audio_file.name).stem, detector=detector
        )
    except (ValueError, TypeError, json.JSONDecodeError, RuntimeError) as error:
        st.error(f"Could not analyze these files: {error}")
        return None


def list_project_recordings() -> list[tuple[str, Path, Path]]:
    """List paired WAV + JSON recordings across project data folders."""
    entries: list[tuple[str, Path, Path]] = []
    folders = (
        (DEMO_DATA_DIR, "demo", False),
        (REAL_SPLASH_55_DIR, "real_splash_55", False),
        (REAL_SPLASH_DATA_DIR, "real_splash_well", False),
        (FIELD_RICH_DATA_DIR, "field_rich", False),
        (DISTURBED_DATA_DIR, "disturbed", False),
        (SCENARIO_DATA_DIR, "scenarios", False),
        (RAW_DATA_DIR, "raw", True),
        (SYNTHETIC_DATA_DIR, "synthetic", False),
    )
    for folder, label, reverse in folders:
        if not folder.exists():
            continue
        metas = [p for p in sorted(folder.glob("rec_*.json"), reverse=reverse) if not p.name.endswith(".labels.json")]
        for meta_path in metas:
            wav_path = meta_path.with_suffix(".wav")
            if wav_path.exists():
                entries.append((f"{label}/{meta_path.stem}", wav_path, meta_path))
    return entries


def render_project_data_source(detector: str = "threshold") -> dict | None:
    """Allow selecting an existing recording pair from data/ folders."""
    entries = list_project_recordings()
    if not entries:
        st.info("No saved recordings found in `data/` yet.")
        return None

    demo_count = sum(1 for label, _, _ in entries if label.startswith("demo/"))
    real_splash_55_count = sum(1 for label, _, _ in entries if label.startswith("real_splash_55/"))
    real_splash_count = sum(1 for label, _, _ in entries if label.startswith("real_splash_well/"))
    field_rich_count = sum(1 for label, _, _ in entries if label.startswith("field_rich/"))
    disturbed_count = sum(1 for label, _, _ in entries if label.startswith("disturbed/"))
    scenario_count = sum(1 for label, _, _ in entries if label.startswith("scenarios/"))
    raw_count = sum(1 for label, _, _ in entries if label.startswith("raw/"))
    syn_count = sum(1 for label, _, _ in entries if label.startswith("synthetic/"))

    with st.container(border=True):
        st.markdown('<div class="section-label">Step 1 · Saved Project Library</div>', unsafe_allow_html=True)
        st.caption(
            f"Browse **{demo_count} demo** (`data/demo/`), **{real_splash_55_count} real_splash_55** (`data/real_splash_55/`), "
            f"**{real_splash_count} real_splash_well** (`data/real_splash_well/`), "
            f"**{field_rich_count} field_rich** (`data/field_rich/`), "
            f"**{disturbed_count} disturbed** (`data/disturbed/`), **{scenario_count} scenarios** (`data/scenarios/`), "
            f"**{raw_count} real** (`data/raw/`), and **{syn_count} synthetic** (`data/synthetic/`) recordings."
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


def _render_recording_health(audio: np.ndarray, flags: list[str]) -> None:
    """Summarize capture level and give practical guidance for detector warnings."""
    with st.container(border=True):
        st.markdown("### Recording health")
        st.caption("A quick check of audio level and the detector’s warnings.")
        if audio.size == 0:
            st.warning("This recording is empty. Check the connection, then record again.")
            return

        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        clipped_pct = float(np.mean(np.abs(audio) >= 0.999) * 100.0)
        a, b, c = st.columns(3)
        a.metric("Peak level", f"{peak:.3f} / 1.000", help="Largest absolute sample; 1.000 is the digital limit.")
        b.metric("Average level", f"{rms:.4f}", help="RMS level across the full recording.")
        c.metric("At digital limit", f"{clipped_pct:.2f}%", help="Samples at or very near the maximum representable level.")

        if clipped_pct >= 0.1:
            st.warning(
                "**Audio is clipping.** Move the mic farther from loud impacts or reduce input gain if available, then record again.",
            )
        elif peak < 0.01:
            st.warning(
                "**Very quiet signal.** Check mic power and wiring, then confirm the live input level moves when you make a sound.",
            )

        if "no_echo" in flags:
            st.info(
                "**Echo not confirmed.** Look for a splash followed by a later sound in the waveform. Reduce nearby noise and try another drop from the intended mic position.",
            )
        if "low_snr" in flags:
            st.info(
                "**Recording is noisy or uncertain.** Reduce background noise, keep the mic and wiring still, and repeat the drop. Compare repeated estimates with a known depth before relying on them.",
            )
        if not flags and clipped_pct < 0.1 and peak >= 0.01:
            st.success("No capture or detector warnings for this recording.")


def format_depth_m(depth_m: float | None) -> str:
    """Show shallow bucket-scale depths in centimeters and >= 1.0 m depths in meters."""
    if depth_m is None:
        return "No estimate"
    return f"{depth_m * 100:.1f} cm" if depth_m < 1.0 else f"{depth_m:.2f} m"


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

    _render_recording_health(audio, result.get("flags", []))

    auto_note = st.session_state.pop("live_auto_stop_note", None)
    if auto_note:
        st.success(auto_note)

    temp_val = meta.get("temp_c")
    temp_display = f"{float(temp_val):.1f} °C" if temp_val is not None else "20.0 °C (default)"
    freefall_time_s = diagnostics.get("depth_inputs", {}).get("freefall_time_s")
    if result.get("method") == "freefall" and freefall_time_s is not None:
        delay_label = "⏱️ Free-fall ToF"
        delay_display = f"{float(freefall_time_s) * 1000:.1f} ms"
        delay_help = "Time from release trigger to splash peak; solved via Δt = sqrt(2d/g) + d/c."
    else:
        delay_label = "⏱️ Echo delay"
        delay_display = f"{result['delay_s'] * 1000:.1f} ms" if result["delay_s"] is not None else "—"
        delay_help = "Round-trip delay between the splash and its returning water-surface echo."

    a, b, c, d, e = st.columns(5)
    a.metric(
        "📏 Estimated depth",
        format_depth_m(result["depth_m"]),
        help="Depth uses splash-to-echo delay when available, or armed release-to-splash free-fall timing (>= 175 ms). Minimum depth is 15 cm with no upper limit.",
    )
    b.metric(
        "🌡️ Water temperature",
        temp_display,
        help="DS18B20 temperature used for speed of sound c = 331.3 + 0.606 × T.",
    )
    c.metric(delay_label, delay_display, help=delay_help)
    d.metric(
        "🎯 Confidence",
        f"{result['confidence']:.0%}",
        help="Combined score from correlation quality, repeated echo spacing, SNR, and detector agreement.",
    )
    e.metric(
        "🔊 Echoes found",
        result["echo_count"],
        help="Number of validated echoes consistent with k × Δt spacing.",
    )

    if result.get("method") == "freefall":
        st.info("Depth computed from armed release-to-splash time of flight (Δt = √(2d/g) + d/c).")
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
            "💾 Save result",
            type="primary",
            key=f"save_result_{result['id']}_{result['detector']}",
            help="Appends this depth result to results/history.csv (visible on the History page).",
        ):
            save_result(result)
            st.success("Saved to analysis history.")
    with mid:
        if st.button(
            "➕ Add to Multi-Test",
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
        format_depth_m(agg["consensus_depth_m"]),
        help="Median depth across agreeing drops.",
    )
    m2.metric(
        "Mean and spread",
        (
            f"{agg['mean_depth_m'] * 100:.1f} cm, spread {agg['std_depth_m'] * 100:.1f} cm"
            if agg["mean_depth_m"] is not None and agg["mean_depth_m"] < 1.0
            else (
                f"{agg['mean_depth_m']:.2f} m, spread {agg['std_depth_m']:.2f} m"
                if agg["mean_depth_m"] is not None
                else "--"
            )
        ),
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
                "Depth": format_depth_m(res["depth_m"]),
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
        "AcoustiWell · Depth analysis",
        "Estimate water depth from a stone splash and returning echo (15 cm+, no max limit) or armed free-fall time of flight.",
        "Borewell acoustics / analysis workspace",
    )
    with st.container(border=True):
        st.markdown('<div class="section-label">STEP 1 / CHOOSE INPUT</div>', unsafe_allow_html=True)
        st.markdown("### Select your audio source")
        st.caption("Choose a saved recording, upload a WAV, or connect the ESP32 microphone.")
        src_col, det_col = st.columns([2, 1])
        with src_col:
            mode = st.radio(
                "Input source",
                ["Live ESP32", "Upload files", "Project data"],
                horizontal=True,
                index=0,
                key="analyze_source_mode",
                help="Upload files is the easiest way to try the analysis. Live ESP32 uses connected hardware; Project data opens saved clips.",
            )
        with det_col:
            detector_options = ["threshold", "ml"] if MODEL_PATH.exists() else ["threshold"]
            with st.expander("Detector settings", expanded=False):
                detector = st.radio(
                    "Detection method",
                    detector_options,
                    horizontal=True,
                    key="analyze_detector_choice",
                    help="Threshold is the standard DSP method. ML uses the trained RandomForest detector.",
                )
    _render_guide_cards(
        [
            ("NEXT / REVIEW RESULT", "Depth and waveform", "See the detected splash, echo, delay, and confidence."),
            ("THEN / CHECK REPEATABILITY", "Add more drops", "Compare repeated recordings in the multi-test summary."),
        ]
    )
    if mode == "Upload files":
        st.info("For a simple demo, upload a WAV recording. A JSON file and live hardware are optional.")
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
    st.set_page_config(page_title="Borewell · Depth analysis", layout="wide")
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
        st.caption("Minimum depth 15 cm · No max limit · Echo + Armed Free-Fall")
    if page == "Analyze":
        render_analyze_page()
    elif page == "Compare":
        render_compare_page()
    else:
        render_history_page()


if __name__ == "__main__":
    main()

