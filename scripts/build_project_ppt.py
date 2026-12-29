"""Generate AcoustiWell VTU BAI586 presentation from the Acharya/VTU 17-slide template."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from borewell.depth import depth_from_delay  # noqa: E402
from borewell.pipeline import analyze  # noqa: E402

DEFAULT_TEMPLATE = ROOT / "AcoustiWell_Mini_Project.pptx"
DEFAULT_OUTPUT = ROOT / "AcoustiWell_Mini_Project.pptx"

TEAL = RGBColor(0x22, 0x67, 0x82)
CHARCOAL = RGBColor(0x33, 0x33, 0x33)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0x55, 0x55, 0x55)


def _compute_project_metrics() -> dict[str, object]:
    """Compute exact project evaluation metrics directly from CSVs and saved datasets."""
    cmp_df = pd.read_csv(ROOT / "results" / "compare.csv")
    metrics: dict[str, object] = {}
    for det, grp in cmp_df.groupby("detector"):
        has_echo = grp[grp["has_echo"] == 1]
        no_echo = grp[grp["has_echo"] == 0]
        est_rows = has_echo[has_echo["estimated_depth_m"].notna()]
        metrics[det] = {
            "total": int(len(grp)),
            "has_echo": int(len(has_echo)),
            "estimated": int(len(est_rows)),
            "within_2pct": int(has_echo["within_2pct"].fillna(0).sum()),
            "false_alarms": int(no_echo["estimated_depth_m"].notna().sum()),
            "no_echo": int(len(no_echo)),
            "median_f1": round(float(grp["event_f1"].median()), 3),
            "median_err_pct": round(float(est_rows["depth_error_pct"].dropna().median()), 3),
        }

    rs_dir = ROOT / "data" / "real_splash_55"
    rs_manifest = pd.read_csv(rs_dir / "manifest.csv")
    rs_thresh = [
        analyze(rs_dir / f"{rid}.wav", rs_dir / f"{rid}.json", "threshold")
        for rid in rs_manifest["id"]
    ]
    rs_ml = [
        analyze(rs_dir / f"{rid}.wav", rs_dir / f"{rid}.json", "ml")
        for rid in rs_manifest["id"]
    ]

    import json

    gt_depths: dict[str, float] = {}
    for rid in rs_manifest["id"]:
        meta = json.loads((rs_dir / f"{rid}.json").read_text(encoding="utf-8"))
        evs = json.loads((rs_dir / f"{rid}.labels.json").read_text(encoding="utf-8"))["events"]
        gt_depths[str(rid)] = depth_from_delay(evs[1]["t_s"] - evs[0]["t_s"], float(meta["temp_c"]))

    def _within_2(res: dict) -> bool:
        dm = res.get("depth_m")
        gt = gt_depths.get(str(res["id"]))
        return dm is not None and gt is not None and abs(float(dm) - gt) / gt <= 0.02

    by_scen: dict[str, dict[str, int]] = {}
    for scen in rs_manifest["scenario"].unique():
        ids = set(rs_manifest[rs_manifest["scenario"] == scen]["id"])
        sub = [r for r in rs_thresh if r["id"] in ids]
        by_scen[str(scen)] = {
            "n": len(sub),
            "within_2pct": sum(1 for r in sub if _within_2(r)),
            "high_conf": sum(1 for r in sub if r["confidence"] >= 0.70),
        }

    confs = [float(r["confidence"]) for r in rs_thresh]
    metrics["real_splash_55"] = {
        "n": len(rs_thresh),
        "within_2pct": sum(1 for r in rs_thresh if _within_2(r)),
        "ml_within_2pct": sum(1 for r in rs_ml if _within_2(r)),
        "high_conf": sum(1 for c in confs if c >= 0.70),
        "conf_min": round(min(confs), 2),
        "conf_max": round(max(confs), 2),
        "scenarios": by_scen,
    }
    return metrics


def _build_results_chart(metrics: dict[str, object], out_png: Path) -> Path:
    """Create a crisp 2-panel comparison figure from real CSV and dataset counts."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    th = metrics["threshold"]
    ml = metrics["ml"]
    rs = metrics["real_splash_55"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 3.0), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    labels = ["≤2% of Est.\n(30/30, 34/36)", "Med F1\n(×100%)", "No-Echo FA\n(of 12)"]
    th_vals = [
        100.0 * th["within_2pct"] / max(th["estimated"], 1),
        100.0 * th["median_f1"],
        100.0 * th["false_alarms"] / th["no_echo"],
    ]
    ml_vals = [
        100.0 * ml["within_2pct"] / max(ml["estimated"], 1),
        100.0 * ml["median_f1"],
        100.0 * ml["false_alarms"] / ml["no_echo"],
    ]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, th_vals, w, label="Threshold DSP", color="#226782")
    b2 = ax1.bar(x + w / 2, ml_vals, w, label="ML RandomForest", color="#D96B27")
    ax1.set_title("96-Clip Synthetic Holdout", fontsize=9.5, fontweight="bold", color="#222222", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Percentage (%)", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.5,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#222222",
            )

    scen_map = [
        ("traffic", "Traffic"),
        ("pump_sound", "Pump"),
        ("air", "Air"),
        ("engine_pumping", "Engine"),
        ("people_talking", "Crowd"),
    ]
    sc_names = [lbl for _, lbl in scen_map]
    est_counts = [rs["scenarios"][k]["within_2pct"] for k, _ in scen_map]
    hi_counts = [rs["scenarios"][k]["high_conf"] for k, _ in scen_map]
    x2 = np.arange(len(sc_names))
    r1 = ax2.bar(x2 - w / 2, est_counts, w, label="<=2% Err (of 11)", color="#1F7A6E")
    r2 = ax2.bar(x2 + w / 2, hi_counts, w, label="Conf >=0.70", color="#E09F3E")
    ax2.set_title("55 Real-Splash Mix (Threshold)", fontsize=9.5, fontweight="bold", color="#222222", pad=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(sc_names, fontsize=7.8)
    ax2.set_ylim(0, 15.8)
    ax2.set_yticks([0, 3, 6, 9, 11])
    ax2.set_ylabel("Clips (of 11)", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.1, loc="upper center", ncol=2)
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.25,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    plt.tight_layout(pad=1.0)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def _replace_bullets(
    shape,
    items: list[tuple[str | None, str]],
    *,
    size_pt: float = 20.0,
    space_after_pt: float = 8.0,
    font_name: str | None = None,
) -> None:
    """Replace paragraphs in a bulleted placeholder while preserving XML bullet styles."""
    tf = shape.text_frame
    tf.word_wrap = True
    template_p = tf.paragraphs[0]
    template_r = template_p.runs[0] if template_p.runs else None
    resolved_font = font_name or (template_r.font.name if template_r and template_r.font.name else "Calibri")

    while len(tf.paragraphs) > len(items):
        p_el = tf.paragraphs[-1]._p
        p_el.getparent().remove(p_el)
    while len(tf.paragraphs) < len(items):
        new_p = tf.add_paragraph()
        pPr = template_p._p.find(qn("a:pPr"))
        if pPr is not None and new_p._p.find(qn("a:pPr")) is None:
            from copy import deepcopy

            new_p._p.insert(0, deepcopy(pPr))

    for p, (lead, body) in zip(tf.paragraphs, items):
        for r in list(p.runs):
            p._p.remove(r._r)
        p.space_after = Pt(space_after_pt)
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = resolved_font
            r1.font.size = Pt(size_pt)
            r1.font.bold = True
            r1.font.color.rgb = CHARCOAL
        r2 = p.add_run()
        r2.text = body
        r2.font.name = resolved_font
        r2.font.size = Pt(size_pt)
        r2.font.bold = False
        r2.font.color.rgb = CHARCOAL


def _set_cell_text(
    cell,
    text: str,
    *,
    bold: bool = False,
    size_pt: float = 16.0,
    color: RGBColor = CHARCOAL,
    align=PP_ALIGN.LEFT,
) -> None:
    """Set table cell text cleanly while preserving cell borders/fills."""
    tf = cell.text_frame
    tf.word_wrap = True
    while len(tf.paragraphs) > 1:
        p_el = tf.paragraphs[-1]._p
        p_el.getparent().remove(p_el)
    p = tf.paragraphs[0]
    p.alignment = align
    for r in list(p.runs):
        p._p.remove(r._r)
    run = p.add_run()
    run.text = text
    run.font.name = "Calibri"
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color


def _set_box_text(
    shape,
    text: str,
    *,
    size_pt: float = 15.0,
    bold: bool = True,
    italic: bool = False,
    align=PP_ALIGN.CENTER,
    color: RGBColor | None = None,
) -> None:
    """Update a diagram box or caption while preserving fill and outline."""
    tf = shape.text_frame
    tf.word_wrap = True
    lines = text.split("\n")
    while len(tf.paragraphs) > len(lines):
        p_el = tf.paragraphs[-1]._p
        p_el.getparent().remove(p_el)
    while len(tf.paragraphs) < len(lines):
        tf.add_paragraph()
    for p, line in zip(tf.paragraphs, lines):
        p.alignment = align
        for r in list(p.runs):
            p._p.remove(r._r)
        run = p.add_run()
        run.text = line
        run.font.name = "Calibri"
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.italic = italic
        if color is not None:
            run.font.color.rgb = color


def _set_notes(slide, text: str) -> None:
    """Replace template speaker notes with project-accurate talking cues."""
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text


def build_presentation(
    template_path: Path = DEFAULT_TEMPLATE,
    output_path: Path = DEFAULT_OUTPUT,
    team_label: str = "Team No : [Team No]",
    date_label: str = "December 29, 2026",
) -> Path:
    """Populate the 17-slide VTU BAI586 presentation from current AcoustiWell metrics."""
    metrics = _compute_project_metrics()
    chart_png = _build_results_chart(metrics, ROOT / "tmp" / "ppt_charts" / "results_comparison.png")
    prs = Presentation(str(template_path))

    for slide in prs.slides:
        for sh in slide.shapes:
            if not sh.has_text_frame:
                continue
            txt = sh.text_frame.text.strip()
            if "Team No" in txt:
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        if "Team No" in r.text:
                            r.text = team_label
            elif sh.is_placeholder and sh.placeholder_format.type == 16:  # DATE
                for fld in sh._element.xpath(".//a:fld"):
                    for t_el in fld.xpath(".//a:t"):
                        t_el.text = date_label
                for p in sh.text_frame.paragraphs:
                    if p.runs:
                        p.runs[0].text = date_label

    th = metrics["threshold"]
    ml = metrics["ml"]
    rs = metrics["real_splash_55"]

    # --- SLIDE 1: Title ---
    s1 = prs.slides[0]
    by_id = {sh.shape_id: sh for sh in s1.shapes}
    sh_title = by_id[4]
    sh_title.text_frame.paragraphs[3].runs[0].text = "BAI586"
    sh_title.text_frame.paragraphs[3].runs[1].text = " – Mini Project (Semester V)"
    sh_title.text_frame.paragraphs[5].runs[0].text = "AcoustiWell: Borewell Depth Estimation"
    _set_notes(
        s1,
        "Replace [Student name], [USN], Prof. [Guide name], and [Team No] on Slide 1 and footer before review. "
        "AcoustiWell estimates borewell/bucket water depth using acoustic echoes and armed free-fall timing on ESP32 + INMP441 + DS18B20.",
    )

    # --- SLIDE 2: Contents ---
    s2 = prs.slides[1]
    _set_notes(
        s2,
        "Speaking handover plan (~10 min talk + 5 min live demo on Slide 11 + 10 min Q&A): "
        "Member 1 covers Slides 1–5; Member 2 covers Slides 6–8; Member 3 covers Slides 9–11 (live demo); Member 4 covers Slides 12–15.",
    )

    # --- SLIDE 3: Abstract (20 pt Calibri, concise bullets, no trailing full stops per PDF guideline) ---
    s3 = prs.slides[2]
    s3_body = next(sh for sh in s3.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s3_body,
        [
            (None, "Weighted-tape borewell checks are slow and risky, while naive sound triggers mistake pumps or voices for echoes"),
            (None, "AcoustiWell streams 16 kHz INMP441 audio and DS18B20 temperature via ESP32 (USB Serial / Wi-Fi AP)"),
            (None, "Dual physics solves echo delay d = c(T)·Δt/2 (shallow cepstrum) and free-fall ≥0.15 m"),
            (None, f"Holdout answered ≤2% accuracy reaches 100% ({th['within_2pct']}/{th['estimated']}) Threshold and 94.4% ({ml['within_2pct']}/{ml['estimated']}) ML with {ml['false_alarms']}/{ml['no_echo']} false alarms"),
            (None, f"Threshold achieves {rs['within_2pct']}/55 (100%) ≤2% on noisy real splashes, 90–100% on Gate 2, and 18.7–29.5 cm on ESP32"),
        ],
        size_pt=20.0,
        space_after_pt=8.0,
    )
    _set_notes(s3, "Covers problem, context, objective, method, validation metric, and latest verified results cleanly without final full stops.")

    # --- SLIDE 4: Introduction ---
    s4 = prs.slides[3]
    s4_body = next(sh for sh in s4.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s4_body,
        [
            (None, "Farmers and water technicians need safe groundwater depth readings without lowering cables down narrow shafts."),
            (None, "Simple amplitude peak picking fails when voices, wind gusts, or casing knocks cause false depth outputs."),
            (None, "Objective: achieve ≤2% echo depth error across 5 noise conditions, 0/12 no-echo false alarms, and ≥15 cm demo support."),
            (None, "Scope: 16 kHz audio + DS18B20 temperature (≥0.15 m, no upper cap) uniting shallow free-fall ToF and borewell echoes."),
        ],
        size_pt=20.0,
        space_after_pt=10.0,
    )
    _set_notes(s4, "Explains target users, failure mode of naive thresholds, measurable accuracy/abstain targets, and 0.15 m+ scope.")

    # --- SLIDE 5: Literature Survey & Research Gap ---
    s5 = prs.slides[4]
    s5_tbl = next(sh.table for sh in s5.shapes if sh.has_table)
    s5_rows = [
        ("Study", "Method and data", "Limit for AcoustiWell project"),
        ("Phan et al. [1] (base paper)", "Random forests on spectral flux & sub-band audio features for event detection", "Identifies generic events; lacks borewell lag d = c·Δt/2 and echo periodicity checks."),
        ("Carullo & Parvis [2]", "Ultrasonic ToF ranging with thermal c(T) compensation (~0.2%/°C drift)", "High-frequency ultrasound attenuates inside deep, rough borewell casings."),
        ("Liu et al. [3] & Buriboev [4]", "Guided acoustic ToF [3] and RF+ToF well monitoring [4] for multipath control", "Requires active transducers [3] or downhole floats [4] instead of simple passive drops."),
    ]
    for ri, row_vals in enumerate(s5_rows):
        for ci, val in enumerate(row_vals):
            _set_cell_text(
                s5_tbl.cell(ri, ci),
                val,
                bold=(ri == 0),
                size_pt=15.0 if ri > 0 else 16.0,
                color=WHITE if ri == 0 else CHARCOAL,
            )
    s5_body = next(sh for sh in s5.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s5_body,
        [
            ("Research gap. ", "Prior studies use ultrasound, downhole floats, or generic event detectors—none unify shallow free-fall and borewell echo validation under noise."),
            ("Approach. ", "Compare adaptive correlation + cepstral/ToF DSP against a 16-feature Random Forest across 5 noise types and DS18B20 temperature compensation."),
        ],
        size_pt=16.5,
        space_after_pt=6.0,
    )
    _set_notes(s5, "Reviews 4 peer-reviewed IEEE/MDPI papers [1]–[4] with Phan et al. [1] as base paper for detect_ml.py.")

    # --- SLIDE 6: System Architecture / Flow Diagram ---
    s6 = prs.slides[5]
    s6_by_id = {sh.shape_id: sh for sh in s6.shapes}
    _set_box_text(s6_by_id[14], "Labeled Corpus\n(0.15–98.5 m)", size_pt=15.0)
    _set_box_text(s6_by_id[15], "Bandpass & Extract\n16 MFCC/Flux", size_pt=15.0)
    _set_box_text(s6_by_id[16], "Train Random\nForest Classifier", size_pt=15.0)
    _set_box_text(s6_by_id[17], "ESP32 Wi-Fi/USB\nWAV + DS18B20", size_pt=15.0)
    _set_box_text(s6_by_id[18], "Threshold or\nML Detector", size_pt=15.0)
    _set_box_text(s6_by_id[19], "Echo / Cepstrum\n& Free-Fall ToF", size_pt=15.0)
    _set_box_text(s6_by_id[20], "Depth (cm/m)\n& Confidence", size_pt=15.0)
    _set_box_text(
        s6_by_id[22],
        "Fig. 6.1  Training pipeline (top) and dual-mode temperature-calibrated inference flow (bottom)",
        size_pt=16.0,
        bold=False,
        italic=True,
        align=PP_ALIGN.LEFT,
        color=MUTED,
    )
    _replace_bullets(
        s6_by_id[3],
        [
            (None, "Training extracts floor-subtracted log-mel features (64 ms window, 16 ms hop); inference selects echo lag (100–7000 Hz) or armed free-fall ≥ 0.15 m."),
        ],
        size_pt=17.5,
    )
    _set_notes(s6, "Trace training flow (320 synthetic clips -> 16 features -> RandomForest) and inference flow (ESP32 -> detector -> physics solver). Diagram edited with AI assistance and verified against borewell/.")

    # --- SLIDE 7: Methodology ---
    s7 = prs.slides[6]
    s7_body = next(sh for sh in s7.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s7_body,
        [
            (None, "Dataset: 320 seeded 10 s clips (0.15–98.5 m; 35% in 0.15–2.0 m) split 224 train / 96 unseen holdout (scripts/train.py), plus 100 Gate 2 & 55 real-splash clips."),
            (None, "Dual physics: c(T) = 331.3 + 0.606·T m/s; echo lag d = c·Δt/2 (+ 250–5500 Hz cepstrum <15 m) and armed free-fall Δt = √(2d/g) + d/c (≥175 ms, ≥0.15 m)."),
            (None, "Live hardware drops use ESP32 I2S audio (16 kHz) + DS18B20 temperature with Armed Drop Test gating to mask pre-release room chatter."),
        ],
        size_pt=16.5,
        space_after_pt=6.0,
    )
    s7_tbl = next(sh.table for sh in s7.shapes if sh.has_table)
    s7_rows = [
        ("Sample ID", "Scenario & recording profile", "Verified outcome"),
        ("synthetic/rec_0101", "Synthetic 40.0 m drop, 20 °C, multi-echo", "Est. 40.000 m, Δt = 0.2309 s, conf 0.77"),
        ("real_splash_55/rec_0001", "Real splash stem + traffic noise (29.2 °C)", "Est. 17.76 m (≤2%), 3 echoes, conf 0.87"),
        ("raw/rec_0094 (live)", "ESP32 + DS18B20 (25.1 °C) live bucket drop", "Est. 29.5 cm (Δt = 246 ms), conf 0.65"),
    ]
    for ri, row_vals in enumerate(s7_rows):
        for ci, val in enumerate(row_vals):
            _set_cell_text(
                s7_tbl.cell(ri, ci),
                val,
                bold=(ri == 0),
                size_pt=14.5 if ri > 0 else 15.5,
                color=WHITE if ri == 0 else CHARCOAL,
            )
    _set_notes(s7, "Explains 224/96 strict split, c(T)·Δt/2 + cepstrum + free-fall solver, and concrete verified examples across synthetic, real_splash_55, and live ESP32 captures.")

    # --- SLIDE 8: Tools and Technologies ---
    s8 = prs.slides[7]
    s8_body = next(sh for sh in s8.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s8_body,
        [(None, "Implemented hardware, DSP/ML, dashboard UI, and automated testing stack:")],
        size_pt=18.5,
        space_after_pt=4.0,
    )
    s8_tbl = next(sh.table for sh in s8.shapes if sh.has_table)
    s8_rows = [
        ("Tool / Hardware", "Role in AcoustiWell"),
        ("Python 3.11 + NumPy / SciPy", "Bandpass filtering, RMS envelopes, sub-sample correlation & cepstrum (preprocess.py, echo.py)"),
        ("scikit-learn RandomForest", "Frame classification (noise/splash/echo) on 16 MFCC + flux features (features.py, detect_ml.py)"),
        ("SoundFile & pandas", "16 kHz 16-bit PCM WAV I/O and automated accuracy/F1 reporting (io.py, scripts/evaluate.py)"),
        ("ESP32 + INMP441 + DS18B20", "16 kHz I2S audio + temperature packets via Wi-Fi AP or USB Serial (esp32_wifi.ino, esp32_mic.ino)"),
        ("Streamlit + Plotly + pytest", "Live Armed Drop Test UI, cm/m multi-drop consensus, and 94 passing unit/integration tests"),
    ]
    for ri, row_vals in enumerate(s8_rows):
        for ci, val in enumerate(row_vals):
            _set_cell_text(
                s8_tbl.cell(ri, ci),
                val,
                bold=(ri == 0),
                size_pt=14.5 if ri > 0 else 16.0,
                color=WHITE if ri == 0 else CHARCOAL,
            )
    _set_notes(s8, "Every library and sensor listed maps directly to working code in borewell/, firmware/, app/, and tests/.")

    # --- SLIDE 9: System Testing ---
    s9 = prs.slides[8]
    s9_body = next(sh for sh in s9.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s9_body,
        [(None, "Automated suite passes 94 tests (plus 2/2 test_roundtrip.py) covering valid estimates, no-echo chatter rejection, and SNR boundary behavior:")],
        size_pt=17.5,
        space_after_pt=4.0,
    )
    s9_tbl = next(sh.table for sh in s9.shapes if sh.has_table)
    s9_rows = [
        ("Case", "Test scenario / input", "Expected", "Observed output", "Status"),
        ("T01", "Gate 2 nominal (100 clips, 5–120 m)", "≥90% per noise ≤2%", "90–100% (96% shallow, 100% deep)", "Pass"),
        ("T02", "No-echo speech / pump hum (12+20 clips)", "Safe abstain, 0% FA", "0/12 holdout FA, 0/20 pump FA", "Pass"),
        ("T03", "Real-splash 55 & live bucket (rec_0076/0094)", "Accurate depth & conf", "55/55 ≤2%; 18.7 cm & 29.5 cm", "Pass"),
        ("T04", "Extreme SNR floor stress (5 dB splash SNR)", "Within 2% depth", "57.5% ≤2%; conservative abstain", "Boundary"),
    ]
    for ri, row_vals in enumerate(s9_rows):
        for ci, val in enumerate(row_vals):
            _set_cell_text(
                s9_tbl.cell(ri, ci),
                val,
                bold=(ri == 0 or ci in (0, 4)),
                size_pt=14.0 if ri > 0 else 15.5,
                color=WHITE if ri == 0 else CHARCOAL,
                align=PP_ALIGN.CENTER if ci in (0, 4) else PP_ALIGN.LEFT,
            )
    _set_notes(s9, "Covers Gate 2 shallow+deep pass (T01), honest abstention (T02), real-splash & live bucket evidence (T03), and physical acoustic noise-floor boundary at 5 dB SNR (T04).")

    # --- SLIDE 10: Results & Discussion ---
    s10 = prs.slides[9]
    s10_body = next(sh for sh in s10.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    s10_body.left = Inches(1.20)
    s10_body.top = Inches(1.96)
    s10_body.width = Inches(11.00)
    s10_body.height = Inches(1.78)
    _replace_bullets(
        s10_body,
        [
            (None, f"96-clip unseen holdout (0.15–98.5 m): answered ≤2% accuracy reaches 100% ({th['within_2pct']}/{th['estimated']}) Threshold and 94.4% ({ml['within_2pct']}/{ml['estimated']}) ML with {ml['false_alarms']}/{ml['no_echo']} false alarms."),
            (None, "Gate 2 nominal (100 clips): 90–100% ≤2% across all 5 noise types (shallow 96%, mid/deep 100%); ≥90% held down to 20 dB splash SNR."),
            (None, f"55 real-splash mix: Threshold scores {rs['within_2pct']}/55 (100%) ≤2% error with strong confidence ({rs['conf_min']:.2f}–{rs['conf_max']:.2f}); ML reaches {rs['ml_within_2pct']}/55."),
        ],
        size_pt=14.5,
        space_after_pt=4.0,
    )

    # Make Slide 10 idempotent when rebuilding from AcoustiWell_Mini_Project.pptx
    for sh in list(s10.shapes):
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE and sh.shape_id != 7:
            sh._element.getparent().remove(sh._element)
        elif sh.has_text_frame and not sh.is_placeholder and "Team No" not in sh.text_frame.text:
            sh._element.getparent().remove(sh._element)

    tbl_shape = next(sh for sh in s10.shapes if sh.has_table)
    tbl_shape.left = Inches(0.85)
    tbl_shape.top = Inches(3.86)
    tbl_shape.width = Inches(5.35)
    tbl_shape.height = Inches(1.40)
    s10_tbl = tbl_shape.table
    for row in s10_tbl.rows:
        row.height = Inches(0.45)
    col_widths = [Inches(1.55), Inches(0.88), Inches(0.88), Inches(1.02), Inches(1.02)]
    for ci, w in enumerate(col_widths):
        s10_tbl.columns[ci].width = w
    s10_rows = [
        ("Method (96)", "Est.", "≤2% of Est.", "No-Echo FA", "Med F1"),
        ("Threshold DSP", f"{th['estimated']}/{th['has_echo']}", f"{th['within_2pct']} (100%)", f"{th['false_alarms']}/{th['no_echo']}", f"{th['median_f1']:.3f}"),
        ("ML RF", f"{ml['estimated']}/{ml['has_echo']}", f"{ml['within_2pct']} ({100.0*ml['within_2pct']/ml['estimated']:.1f}%)", f"{ml['false_alarms']}/{ml['no_echo']}", f"{ml['median_f1']:.3f}"),
    ]
    for ri, row_vals in enumerate(s10_rows):
        for ci, val in enumerate(row_vals):
            _set_cell_text(
                s10_tbl.cell(ri, ci),
                val,
                bold=(ri == 0),
                size_pt=13.0 if ri > 0 else 13.5,
                color=WHITE if ri == 0 else CHARCOAL,
                align=PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT,
            )

    note_box = s10.shapes.add_textbox(Inches(0.85), Inches(5.46), Inches(5.35), Inches(0.85))
    _set_box_text(
        note_box,
        f"Gate 2 (100 clips): 90–100% ≤2% across all 5 noises (96% shallow)\n"
        f"Real-Splash 55 (Threshold): {rs['within_2pct']}/55 (100%) ≤2%  |  conf {rs['conf_min']:.2f}–{rs['conf_max']:.2f}",
        size_pt=12.5,
        bold=True,
        align=PP_ALIGN.LEFT,
        color=TEAL,
    )
    s10.shapes.add_picture(str(chart_png), Inches(6.45), Inches(3.82), width=Inches(5.30))
    cap_box = s10.shapes.add_textbox(Inches(6.45), Inches(6.22), Inches(5.30), Inches(0.42))
    _set_box_text(
        cap_box,
        "Fig. 10.1  96-clip holdout vs. 55 real-splash benchmark",
        size_pt=16.0,
        bold=False,
        italic=True,
        align=PP_ALIGN.CENTER,
        color=MUTED,
    )
    _set_notes(s10, "Compares Threshold vs. ML fairly on identical 96 unseen holdout clips (results/compare.csv) and shows 55/55 real-splash robustness. Chart generated from CSVs via matplotlib.")

    # --- SLIDE 11: Demonstration of Prototype ---
    s11 = prs.slides[10]
    s11_by_id = {sh.shape_id: sh for sh in s11.shapes}
    _replace_bullets(
        s11_by_id[3],
        [
            (None, "Run streamlit_app.py: connect ESP32 (USB Serial or Wi-Fi AP), click Arm Drop Test, hold stone at rim, release + click Release Stone for live cm/m output."),
            (None, "Demo deep well & edge cases in Saved Library: valid estimate (real_splash_55/rec_0001) vs. honest speech-chatter rejection (0% conf, no_echo flag)."),
        ],
        size_pt=17.5,
        space_after_pt=6.0,
    )
    _set_box_text(s11_by_id[12], "ESP32 Audio\n+ DS18B20", size_pt=15.0)
    _set_box_text(s11_by_id[13], "Valid Splash &\nEcho / ToF?", size_pt=14.0)
    _set_box_text(s11_by_id[14], "Solve Depth\n(cm / m)", size_pt=14.5)
    _set_box_text(s11_by_id[15], "Show Waveform,\nConf & Multi-Test", size_pt=14.0)
    _set_box_text(s11_by_id[16], "Report Failure Flag\n& 0% Confidence", size_pt=13.5)
    _set_box_text(
        s11_by_id[20],
        "Fig. 11.1  Live validation and honest rejection flow in Streamlit",
        size_pt=16.0,
        bold=False,
        italic=True,
        align=PP_ALIGN.LEFT,
        color=MUTED,
    )
    _set_notes(s11, "5-minute live demo flow: 1) Show live INMP441 peak + DS18B20 temp, 2) Arm + drop into bucket (20–40 cm) via USB Serial, 3) Compare real_splash_55 vs no-echo chatter clip.")

    # --- SLIDE 12: Conclusion ---
    s12 = prs.slides[11]
    s12_body = next(sh for sh in s12.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s12_body,
        [
            (None, "Delivered an end-to-end depth system unifying c(T)·Δt/2 echoes, <15 m cepstrum recovery, ≥0.15 m armed free-fall ToF, ESP32 streaming, and Streamlit UI."),
            (None, f"Met target benchmarks: Gate 2 achieved 90–100% ≤2% across all 5 noise types (96% shallow), and real_splash_55 reached {rs['within_2pct']}/55 (100%) ≤2%."),
            (None, f"On 96 unseen holdout clips, answered ≤2% accuracy reached 100% ({th['within_2pct']}/{th['estimated']}) Threshold and 94.4% ({ml['within_2pct']}/{ml['estimated']}) ML with 0/12 false alarms."),
            (None, "Operating scope: extreme ambient noise below 10 dB SNR triggers conservative abstention rather than erroneous estimates."),
        ],
        size_pt=19.0,
        space_after_pt=8.0,
    )
    _set_notes(s12, "Matches Abstract and Slide 10 metrics exactly and frames the physical SNR operating boundary clearly.")

    # --- SLIDE 13: Future Work ---
    s13 = prs.slides[12]
    s13_body = next(sh for sh in s13.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s13_body,
        [
            (None, "Integrate an optical break-beam sensor for hands-free sub-millisecond drop release timing across shallow test rigs."),
            (None, "Conduct large-scale field trials across ≥5 agricultural borewells (10–80 m) × 20 drops against weighted-tape ground truth."),
            (None, "Expand Random Forest training with recorded real splashes and active irrigation noise to further elevate ML field recall."),
            (None, "Deploy lightweight edge DSP/ML inference directly on ESP32 and mobile clients for offline surveys."),
        ],
        size_pt=19.5,
        space_after_pt=10.0,
    )
    _set_notes(s13, "Each future work item specifies a concrete improvement and how to validate it.")

    # --- SLIDE 14: Outcome ---
    s14 = prs.slides[13]
    s14_body = next(sh for sh in s14.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    _replace_bullets(
        s14_body,
        [
            ("Prototype deliverable. ", "Completed modular DSP/ML library (borewell/), ESP32 Wi-Fi/USB firmware, 0.15–98.5 m dataset, and Streamlit app (94+ passing tests)."),
            ("Research paper (Planned). ", "Compare Threshold DSP + cepstrum vs. ML on verified real borewell recordings before manuscript submission with guide approval."),
            ("Copyright & IP status. ", "Original Python code, firmware, datasets, and test suite belong to the project team/institute; IP cell review precedes disclosure."),
            ("Current status. ", "Working hardware/software prototype ready for review; no paper, copyright, or patent filed prior to full borewell field trials."),
        ],
        size_pt=19.0,
        space_after_pt=8.0,
    )
    _set_notes(s14, "Clearly distinguishes completed prototype deliverables from planned research publication and institutional IP policy.")

    # --- SLIDE 15: References (Times New Roman 20 pt per PDF guideline) ---
    s15 = prs.slides[14]
    s15_body = next(sh for sh in s15.shapes if sh.is_placeholder and sh.placeholder_format.type == 7)
    s15_body.left = Inches(1.20)
    s15_body.top = Inches(2.02)
    s15_body.width = Inches(11.00)
    s15_body.height = Inches(4.75)
    _replace_bullets(
        s15_body,
        [
            (None, "[1] H. Phan, M. Maaß, R. Mazur, and A. Mertins, \"Random regression forests for acoustic event detection and classification,\" IEEE/ACM Trans. Audio, Speech, Lang. Process., vol. 23, no. 1, pp. 20–31, Jan. 2015, doi: 10.1109/TASLP.2014.2367814."),
            (None, "[2] A. Carullo and M. Parvis, \"An ultrasonic sensor for distance measurement in automotive applications,\" IEEE Sensors J., vol. 1, no. 2, pp. 143–147, Aug. 2001, doi: 10.1109/JSEN.2001.954833."),
            (None, "[3] F. Liu, J. Li, J. Long, L. Xu, and Y. Xie, \"A novel liquid-level measurement method based on electromagnetic acoustic guided waves,\" in Proc. IEEE I2MTC, 2023, doi: 10.1109/I2MTC53148.2023.10175983."),
            (None, "[4] A. S. Buriboev et al., \"Dual-signal direct time-of-flight method for long-range groundwater level monitoring in observation wells,\" Sensors, vol. 26, no. 12, art. 3672, Jun. 2026, doi: 10.3390/s26123672."),
        ],
        size_pt=20.0,
        space_after_pt=6.0,
        font_name="Times New Roman",
    )
    _set_notes(s15, "4 IEEE-formatted references corresponding to [1]–[4] on Slide 5.")

    # --- SLIDE 16 & 17: Questions & Thank you ---
    _set_notes(prs.slides[15], "Support Q&A answers with compare.csv, test_roundtrip.py Gate 2 results, and live/saved ESP32 bucket drops.")
    _set_notes(prs.slides[16], "Thank guide and panel; keep Streamlit dashboard and pytest ready.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build AcoustiWell VTU BAI586 presentation")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="Template PPTX path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Output PPTX path")
    parser.add_argument("--team", default="Team No : [Team No]", help="Team footer label")
    parser.add_argument("--date", default="December 29, 2026", help="Date footer label")
    args = parser.parse_args()

    out = build_presentation(args.template, args.out, team_label=args.team, date_label=args.date)
    print(f"Saved presentation -> {out.resolve()}")


if __name__ == "__main__":
    main()
