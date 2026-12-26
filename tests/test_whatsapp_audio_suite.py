"""Tests for the 48 kHz WhatsApp A/B test_audio suite, web server, and real-splash borewell dataset."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import threading
import urllib.request

import numpy as np
import pandas as pd
import soundfile as sf
from streamlit.testing.v1 import AppTest

from borewell.pipeline import analyze
from scripts.make_real_splash_well_recordings import build_real_splash_well_recordings
from scripts.make_whatsapp_test_audio import SCENARIOS, TARGET_SR, build_test_audio_suite
from scripts.serve_test_audio import create_server
from test_contract import validate_labels, validate_meta


def test_test_audio_wavs_and_clean_scaling(tmp_path: Path):
    # Verify on-disk test_audio/ generated from the uploaded WhatsApp recording
    audio_dir = Path(__file__).resolve().parents[1] / "test_audio"
    manifest = json.loads((audio_dir / "manifest.json").read_text(encoding="utf-8"))
    recs = manifest["recordings"]
    assert len(recs) == 13
    assert manifest["target_sample_rate"] == 48000
    assert manifest["bit_depth"] == 16
    assert manifest["anti_clip_applied"] is False
    assert manifest["shared_scale"] == 1.0

    for rec in recs:
        wav_path = audio_dir / rec["filename"]
        assert wav_path.exists()
        info = sf.info(str(wav_path))
        assert info.samplerate == TARGET_SR
        assert info.subtype == "PCM_16"
        pcm, sr = sf.read(str(wav_path), dtype="int16")
        assert sr == TARGET_SR and pcm.shape[0] > 700_000
        assert int(np.max(np.abs(pcm))) < 32767

    # Also test forced anti-clipping scales ALL files including clean_reference by the exact same amount
    loud_src = tmp_path / "loud_clean.wav"
    sr = 48000
    t = np.arange(sr, dtype=np.float64) / sr
    tone = np.column_stack([0.96 * np.sin(2 * np.pi * 440.0 * t), 0.96 * np.sin(2 * np.pi * 440.0 * t)])
    sf.write(str(loud_src), tone, sr, subtype="PCM_16")
    out_dir = tmp_path / "clipped_out"
    clipped_manifest = build_test_audio_suite(loud_src, out_dir, seed=99)
    assert clipped_manifest["anti_clip_applied"] is True
    scale = clipped_manifest["shared_scale"]
    assert 0.0 < scale < 1.0

    clean_scaled, _ = sf.read(str(out_dir / "clean_reference.wav"), dtype="float64")
    expected_clean_peak = float(np.max(np.abs(tone))) * scale
    assert abs(float(np.max(np.abs(clean_scaled))) - expected_clean_peak) < 1e-3


def test_offline_web_server_plays_every_file_and_exports_csv(tmp_path: Path):
    # Reuse generated test_audio WAVs with isolated reviews.json in tmp_path
    src_dir = Path(__file__).resolve().parents[1] / "test_audio"
    work_dir = tmp_path / "web_audio"
    work_dir.mkdir()
    for p in src_dir.iterdir():
        if p.suffix in {".wav", ".json"} and p.name != "reviews.json":
            (work_dir / p.name).write_bytes(p.read_bytes())

    srv = create_server(work_dir, host="127.0.0.1", port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "48 kHz Audio A/B Test Bench" in html
        assert "http://" not in html and "https://" not in html  # strictly offline

        manifest = json.loads(urllib.request.urlopen(f"{base}/api/manifest").read().decode("utf-8"))
        for rec in manifest["recordings"]:
            wav_bytes = urllib.request.urlopen(f"{base}/audio/{rec['filename']}").read()
            decoded, sr = sf.read(io.BytesIO(wav_bytes), dtype="int16")
            assert sr == 48000 and decoded.shape[0] == rec["frames"]

            req = urllib.request.Request(
                f"{base}/audio/{rec['filename']}",
                headers={"Range": "bytes=0-1023"},
            )
            with urllib.request.urlopen(req) as resp:
                assert resp.status == 206
                assert resp.read(4) == b"RIFF"

        # Save Pass/Fail + notes review and verify CSV export
        payload = json.dumps(
            {
                "id": "traffic_heavy",
                "review": {"status": "Pass", "notes": "=cmd_safe audible clearly"},
            }
        ).encode("utf-8")
        post_req = urllib.request.Request(
            f"{base}/api/reviews",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        assert urllib.request.urlopen(post_req).status == 200

        csv_text = urllib.request.urlopen(f"{base}/api/export.csv").read().decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(rows) == 12
        hit = next(r for r in rows if r["id"] == "traffic_heavy")
        assert hit["status"] == "Pass"
        assert hit["notes"].startswith("'=")
    finally:
        srv.shutdown()
        srv.server_close()


def test_real_splash_well_recordings_and_streamlit():
    target_dir = Path(__file__).resolve().parents[1] / "data" / "real_splash_well"
    wavs = sorted(target_dir.glob("rec_*.wav"))
    assert len(wavs) == 20

    manifest = pd.read_csv(target_dir / "manifest.csv")
    assert len(manifest) == 20
    assert "true_depth_m" not in manifest.columns
    assert float(manifest["min_1s_rms"].min()) >= 0.015

    high_conf = 0
    for wav_path in wavs:
        meta_path = wav_path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = json.loads(wav_path.with_suffix(".labels.json").read_text(encoding="utf-8"))
        validate_meta(meta)
        validate_labels(labels)
        assert meta["source"] == "synthetic"
        assert meta["true_depth_m"] is None
        res = analyze(wav_path, meta_path, detector="threshold")
        assert res["depth_m"] is not None
        if res["confidence"] >= 0.70 and res["echo_count"] >= 2:
            high_conf += 1
    assert high_conf >= 15

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20).run()
    mode_radio = next(r for r in at.radio if r.label == "Input source")
    mode_radio.set_value("Project data").run()
    assert not at.exception
    choice = next(s for s in at.selectbox if s.key == "project_data_choice")
    assert "real_splash_well/rec_0001" in choice.options
    choice.set_value("real_splash_well/rec_0001").run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    depth_val = next(val for label, val in metrics.items() if "Estimated depth" in label)
    assert depth_val != "No estimate"
