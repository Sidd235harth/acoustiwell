"""Streamlit dashboard for borewell depth analysis."""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from borewell.confidence import score  # noqa: E402
from borewell.depth import depth_from_delay, speed_of_sound  # noqa: E402
from borewell.detect_threshold import detect_events  # noqa: E402
from borewell.echo import estimate_delay  # noqa: E402

HISTORY_PATH = ROOT / "results" / "history.csv"
COMPARE_PATH = ROOT / "results" / "compare.csv"


def analyze_audio(audio, sr, meta):
    """Analyze audio with the threshold detector and return contract fields."""
    events = detect_events(audio, sr)
    delay, count, quality = estimate_delay(audio, sr, events)
    flags = ["no_echo"] if not count else (["single_echo"] if count == 1 else [])
    depth = depth_from_delay(delay, meta["temp_c"]) if count else None
    return {
        "id": meta.get("id", "upload"),
        "detector": "threshold",
        "depth_m": depth,
        "delay_s": delay if count else None,
        "c_mps": speed_of_sound(meta["temp_c"]),
        "confidence": score(quality, count, 20, 0, 1),
        "echo_count": count,
        "method": "echo",
        "freefall_depth_m": None,
        "flags": flags,
        "events": [{"type": event.type, "t_s": event.t_s, "strength": event.strength} for event in events],
    }


def apply_theme():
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


def show_header(title, subtitle, eyebrow):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def save_result(result):
    """Append a result row to the local history CSV."""
    row = {key: value for key, value in result.items() if key != "events"}
    row["flags"] = ",".join(row["flags"])
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if HISTORY_PATH.exists():
        new_row = pd.concat([pd.read_csv(HISTORY_PATH), new_row], ignore_index=True)
    new_row.to_csv(HISTORY_PATH, index=False)


def render_analyze_page():
    show_header(
        "Know what’s below.",
        "Estimate borewell water depth from the time between a splash and its returning echo.",
        "Borewell acoustics · analysis workspace",
    )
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
            "**02 · Measure delay**  \nEstimate the time from splash to echo.\n\n"
            "**03 · Estimate depth**  \nApply the speed of sound at the recorded temperature."
        )
        st.caption("Required metadata: `temp_c` (air temperature in °C).")

    if not (audio_file and meta_file):
        st.info("Add both files to see your analysis here.", icon="⬆️")
        return

    try:
        import soundfile as sf

        audio, sample_rate = sf.read(audio_file, dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        meta = json.loads(meta_file.getvalue())
        if "temp_c" not in meta:
            st.error("The metadata JSON needs a `temp_c` value to calculate depth.")
            return
        result = analyze_audio(audio, sample_rate, meta)
    except (ValueError, TypeError, json.JSONDecodeError, RuntimeError) as error:
        st.error(f"Could not analyze these files: {error}")
        return

    st.markdown('<div class="section-label">Analysis result</div>', unsafe_allow_html=True)
    st.markdown(f"## {result['id']}")
    a, b, c, d = st.columns(4)
    a.metric("Estimated depth", f"{result['depth_m']:.2f} m" if result["depth_m"] is not None else "No estimate")
    b.metric("Echo delay", f"{result['delay_s'] * 1000:.1f} ms" if result["delay_s"] is not None else "—")
    c.metric("Confidence", f"{result['confidence']:.0%}")
    d.metric("Echoes found", result["echo_count"])
    if result["flags"]:
        st.warning(" · ".join(flag.replace("_", " ").title() for flag in result["flags"]))

    waveform_tab, event_tab = st.tabs(["Waveform", "Detected events"])
    with waveform_tab:
        times = [index / sample_rate for index in range(len(audio))]
        fig = go.Figure(go.Scatter(x=times, y=audio, mode="lines", name="Audio", line={"color": "#087f75", "width": 1}))
        colors = {"splash": "#e69c3a", "echo": "#2279a5"}
        for event in result["events"]:
            fig.add_vline(x=event["t_s"], line_dash="dash", line_color=colors.get(event["type"], "#758a83"),
                          annotation_text=event["type"], annotation_position="top")
        fig.update_layout(height=350, margin={"l": 10, "r": 10, "t": 25, "b": 10},
                          xaxis_title="Time (s)", yaxis_title="Amplitude", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="white", font={"color": "#315452"}, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with event_tab:
        if result["events"]:
            st.dataframe(pd.DataFrame(result["events"]), use_container_width=True, hide_index=True)
        else:
            st.caption("No events were detected in this recording.")

    left, right = st.columns([1, 3])
    with left:
        if st.button("Save result", type="primary"):
            save_result(result)
            st.success("Saved to analysis history.")
    st.caption(f"Sound speed used: {result['c_mps']:.1f} m/s at {meta['temp_c']} °C · Detector: threshold")


def render_compare_page():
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
    st.dataframe(data, use_container_width=True, hide_index=True)
    numeric_columns = data.select_dtypes(include="number").columns.tolist()
    if "detector" in data.columns and numeric_columns:
        metric = st.selectbox("Chart metric", numeric_columns)
        chart_data = data.groupby("detector", as_index=True)[metric].mean()
        st.bar_chart(chart_data, color="#087f75")


def render_history_page():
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
    st.dataframe(data, use_container_width=True, hide_index=True)


def main():
    st.set_page_config(page_title="Borewell · Depth analysis", page_icon="💧", layout="wide")
    apply_theme()
    with st.sidebar:
        st.markdown("## 💧 Borewell")
        st.caption("Acoustic depth analysis")
        page = st.radio("Workspace", ["Analyze", "Compare", "History"], label_visibility="collapsed")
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
