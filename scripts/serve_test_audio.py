"""Offline single-command local HTTP server and A/B audio test UI for test_audio/."""
from __future__ import annotations

import argparse
import csv
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote, urlparse

DEFAULT_AUDIO_DIR = Path("test_audio")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Audio A/B Robustness Test Bench</title>
<style>
  :root {
    --bg: #f4f7f5;
    --panel: #ffffff;
    --ink: #122625;
    --muted: #5b7270;
    --accent: #0b7a71;
    --accent-soft: #e6f5f3;
    --warn: #b45309;
    --pass: #15803d;
    --pass-bg: #dcfce7;
    --fail: #b91c1c;
    --fail-bg: #fee2e2;
    --border: #d7e2dd;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--ink);
  }
  header {
    background: #103230;
    color: #fff;
    padding: 16px 24px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  header h1 { margin: 0; font-size: 1.25rem; font-weight: 700; }
  header .sub { font-size: 0.88rem; color: #b9d7d3; margin-top: 2px; }
  .header-actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .btn {
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 8px 14px;
    font-size: 0.92rem;
    font-weight: 600;
    cursor: pointer;
    background: var(--accent);
    color: #fff;
  }
  .btn:hover { filter: brightness(0.94); }
  .btn.secondary { background: #fff; color: var(--ink); border-color: var(--border); }
  .btn.active-clean { background: #0f766e; color: #fff; }
  .btn.active-noisy { background: #b45309; color: #fff; }
  .btn.pass-btn.selected { background: var(--pass); color: #fff; border-color: var(--pass); }
  .btn.fail-btn.selected { background: var(--fail); color: #fff; border-color: var(--fail); }
  .layout {
    display: grid;
    grid-template-columns: 330px 1fr;
    gap: 18px;
    padding: 18px 22px;
    max-width: 1460px;
    margin: 0 auto;
  }
  @media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px;
    box-shadow: 0 3px 12px rgba(16, 50, 48, 0.05);
  }
  .scenario-group { margin-bottom: 14px; }
  .scenario-title {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    font-weight: 700;
    margin: 0 0 6px;
  }
  .rec-item {
    width: 100%;
    text-align: left;
    background: #f9fbfa;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
    margin-bottom: 6px;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .rec-item.active { border-color: var(--accent); background: var(--accent-soft); }
  .rec-name { font-size: 0.92rem; font-weight: 600; color: var(--ink); }
  .rec-meta { font-size: 0.78rem; color: var(--muted); margin-top: 2px; }
  .pill {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 999px;
    background: #e5ece9;
    color: #35504d;
    white-space: nowrap;
  }
  .pill.Pass { background: var(--pass-bg); color: var(--pass); }
  .pill.Fail { background: var(--fail-bg); color: var(--fail); }
  .banner {
    background: #fef3c7;
    border: 1px solid #f59e0b;
    color: #78350f;
    padding: 10px 14px;
    border-radius: 10px;
    margin-bottom: 14px;
    font-size: 0.9rem;
  }
  .banner.ok { background: #ecfdf5; border-color: #6ee7b7; color: #065f46; }
  .transport {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    margin-bottom: 14px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }
  .time-readout { font-variant-numeric: tabular-nums; font-weight: 700; color: var(--ink); min-width: 125px; }
  .wave-box { margin-bottom: 14px; }
  .wave-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 0.88rem;
    margin-bottom: 4px;
  }
  .wave-head strong { font-size: 0.95rem; }
  canvas {
    width: 100%;
    height: 150px;
    display: block;
    background: #fbfdfc;
    border: 1px solid var(--border);
    border-radius: 10px;
    cursor: pointer;
  }
  .review-row {
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 14px;
    align-items: start;
    margin-top: 10px;
    padding-top: 12px;
    border-top: 1px solid var(--border);
  }
  @media (max-width: 720px) { .review-row { grid-template-columns: 1fr; } }
  textarea {
    width: 100%;
    min-height: 68px;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 10px;
    font-family: inherit;
    font-size: 0.92rem;
    resize: vertical;
  }
  .stats-line { font-size: 0.84rem; color: #d8ece8; }
  .hint { font-size: 0.8rem; color: var(--muted); margin-top: 6px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>48 kHz Audio A/B Test Bench</h1>
    <div class="sub">Offline synchronized Clean vs. Noisy comparison · Same amplitude scale</div>
  </div>
  <div class="header-actions">
    <span class="stats-line" id="summaryStats">Loading recordings…</span>
    <button class="btn secondary" id="verifyPlayBtn" type="button">Check All Playable</button>
    <a class="btn" id="exportCsvLink" href="/api/export.csv" download="test_audio_reviews.csv">Export CSV</a>
  </div>
</header>

<div class="layout">
  <aside class="card" id="sidebarList">Loading scenarios…</aside>
  <main class="card">
    <div id="clipBanner" class="banner ok" style="display:none"></div>
    <div id="verifyBanner" class="banner ok" style="display:none"></div>

    <div class="transport">
      <button class="btn" id="playPauseBtn" type="button">Play</button>
      <button class="btn secondary" id="stopBtn" type="button">Restart</button>
      <button class="btn active-noisy" id="switchModeBtn" type="button">Listening: Noisy (Switch to Clean)</button>
      <label style="display:flex;align-items:center;gap:6px;font-size:0.86rem;color:var(--muted);">
        <input type="checkbox" id="loopToggle" /> Loop
      </label>
      <span class="time-readout" id="timeReadout">0.00 / 0.00 s</span>
    </div>

    <div class="wave-box">
      <div class="wave-head">
        <strong>Clean Reference (<code>clean_reference.wav</code>)</strong>
        <span id="cleanScaleLabel" style="color:var(--muted);">Scale: ±1.000</span>
      </div>
      <canvas id="cleanCanvas"></canvas>
    </div>

    <div class="wave-box">
      <div class="wave-head">
        <strong id="noisyWaveTitle">Noisy Test File</strong>
        <span id="noisyScaleLabel" style="color:var(--muted);">Same scale: ±1.000</span>
      </div>
      <canvas id="noisyCanvas"></canvas>
      <div class="hint">Click anywhere on either waveform to seek. Press <b>Space</b> to Play/Pause, <b>S</b> to switch Clean ↔ Noisy at the exact same position.</div>
    </div>

    <div class="review-row">
      <div style="display:flex;flex-direction:column;gap:8px;">
        <div style="font-size:0.86rem;font-weight:700;color:var(--muted);">RESULT</div>
        <div style="display:flex;gap:8px;">
          <button class="btn secondary pass-btn" id="markPassBtn" type="button">Pass</button>
          <button class="btn secondary fail-btn" id="markFailBtn" type="button">Fail</button>
          <button class="btn secondary" id="clearMarkBtn" type="button">Clear</button>
        </div>
      </div>
      <div>
        <label for="notesInput" style="display:block;font-size:0.86rem;font-weight:700;color:var(--muted);margin-bottom:4px;">NOTES</label>
        <textarea id="notesInput" placeholder="Write observations about clarity, distortion, echoes, or intelligibility…"></textarea>
        <div class="hint" id="saveStatus">Saved locally.</div>
      </div>
    </div>
  </main>
</div>

<script>
(() => {
  const SCENARIO_ORDER = ["traffic", "pump", "air", "engine_pumping", "people_talking", "all_mixed"];
  let manifest = null;
  let cleanEntry = null;
  let noisyEntries = [];
  let selectedId = null;
  let reviews = {};
  let peaksCache = {};
  let bufferCache = {};
  let yScaleMax = 1.0;

  let audioCtx = null;
  let cleanSrc = null;
  let noisySrc = null;
  let cleanGain = null;
  let noisyGain = null;
  let listenMode = "noisy"; // "clean" | "noisy"
  let isPlaying = false;
  let startCtxTime = 0;
  let playOffset = 0;
  let durationS = 0;
  let rafId = null;

  const sidebarEl = document.getElementById("sidebarList");
  const playPauseBtn = document.getElementById("playPauseBtn");
  const stopBtn = document.getElementById("stopBtn");
  const switchModeBtn = document.getElementById("switchModeBtn");
  const loopToggle = document.getElementById("loopToggle");
  const timeReadout = document.getElementById("timeReadout");
  const noisyWaveTitle = document.getElementById("noisyWaveTitle");
  const cleanScaleLabel = document.getElementById("cleanScaleLabel");
  const noisyScaleLabel = document.getElementById("noisyScaleLabel");
  const cleanCanvas = document.getElementById("cleanCanvas");
  const noisyCanvas = document.getElementById("noisyCanvas");
  const clipBanner = document.getElementById("clipBanner");
  const verifyBanner = document.getElementById("verifyBanner");
  const verifyPlayBtn = document.getElementById("verifyPlayBtn");
  const markPassBtn = document.getElementById("markPassBtn");
  const markFailBtn = document.getElementById("markFailBtn");
  const clearMarkBtn = document.getElementById("clearMarkBtn");
  const notesInput = document.getElementById("notesInput");
  const saveStatus = document.getElementById("saveStatus");
  const summaryStats = document.getElementById("summaryStats");

  function getAudioCtx() {
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new Ctx();
    }
    return audioCtx;
  }

  function currentSelected() {
    return noisyEntries.find((e) => e.id === selectedId) || noisyEntries[0];
  }

  function currentTime() {
    if (!isPlaying || !audioCtx) return playOffset;
    const elapsed = audioCtx.currentTime - startCtxTime;
    const t = playOffset + elapsed;
    if (durationS > 0 && t >= durationS) {
      if (loopToggle.checked) return t % durationS;
      return durationS;
    }
    return t;
  }

  function updateSwitchButton() {
    if (listenMode === "clean") {
      switchModeBtn.textContent = "Listening: Clean Reference (Switch to Noisy)";
      switchModeBtn.className = "btn active-clean";
    } else {
      switchModeBtn.textContent = "Listening: Noisy Test (Switch to Clean)";
      switchModeBtn.className = "btn active-noisy";
    }
  }

  function updateGains() {
    if (!audioCtx || !cleanGain || !noisyGain) return;
    const now = audioCtx.currentTime;
    const cVal = listenMode === "clean" ? 1.0 : 0.0;
    const nVal = listenMode === "noisy" ? 1.0 : 0.0;
    cleanGain.gain.cancelScheduledValues(now);
    noisyGain.gain.cancelScheduledValues(now);
    cleanGain.gain.setValueAtTime(cleanGain.gain.value, now);
    noisyGain.gain.setValueAtTime(noisyGain.gain.value, now);
    cleanGain.gain.linearRampToValueAtTime(cVal, now + 0.008);
    noisyGain.gain.linearRampToValueAtTime(nVal, now + 0.008);
  }

  function stopSources() {
    if (cleanSrc) {
      try { cleanSrc.stop(); } catch (_) {}
      cleanSrc.disconnect();
      cleanSrc = null;
    }
    if (noisySrc) {
      try { noisySrc.stop(); } catch (_) {}
      noisySrc.disconnect();
      noisySrc = null;
    }
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  async function ensureDecoded(filename) {
    if (bufferCache[filename]) return bufferCache[filename];
    const resp = await fetch(`/audio/${encodeURIComponent(filename)}`);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${filename}`);
    const arr = await resp.arrayBuffer();
    const ctx = getAudioCtx();
    const decoded = await ctx.decodeAudioData(arr);
    bufferCache[filename] = decoded;
    return decoded;
  }

  async function startPlayback(offsetSec) {
    const sel = currentSelected();
    if (!sel || !cleanEntry) return;
    const ctx = getAudioCtx();
    if (ctx.state === "suspended") await ctx.resume();
    const [cleanBuf, noisyBuf] = await Promise.all([
      ensureDecoded(cleanEntry.filename),
      ensureDecoded(sel.filename),
    ]);
    durationS = Math.min(cleanBuf.duration, noisyBuf.duration);
    playOffset = Math.max(0, Math.min(offsetSec, Math.max(0, durationS - 0.01)));
    stopSources();

    cleanGain = ctx.createGain();
    noisyGain = ctx.createGain();
    cleanGain.gain.value = listenMode === "clean" ? 1.0 : 0.0;
    noisyGain.gain.value = listenMode === "noisy" ? 1.0 : 0.0;
    cleanGain.connect(ctx.destination);
    noisyGain.connect(ctx.destination);

    cleanSrc = ctx.createBufferSource();
    noisySrc = ctx.createBufferSource();
    cleanSrc.buffer = cleanBuf;
    noisySrc.buffer = noisyBuf;
    cleanSrc.loop = loopToggle.checked;
    noisySrc.loop = loopToggle.checked;
    cleanSrc.connect(cleanGain);
    noisySrc.connect(noisyGain);

    startCtxTime = ctx.currentTime;
    cleanSrc.start(startCtxTime, playOffset);
    noisySrc.start(startCtxTime, playOffset);
    isPlaying = true;
    playPauseBtn.textContent = "Pause";

    noisySrc.onended = () => {
      if (!loopToggle.checked && isPlaying && currentTime() >= durationS - 0.03) {
        isPlaying = false;
        playOffset = 0;
        playPauseBtn.textContent = "Play";
        drawAllWaveforms();
      }
    };
    tick();
  }

  function pausePlayback() {
    if (!isPlaying) return;
    playOffset = currentTime();
    stopSources();
    isPlaying = false;
    playPauseBtn.textContent = "Play";
    drawAllWaveforms();
  }

  function tick() {
    const t = currentTime();
    timeReadout.textContent = `${t.toFixed(2)} / ${durationS.toFixed(2)} s`;
    drawAllWaveforms();
    if (isPlaying) {
      rafId = requestAnimationFrame(tick);
    }
  }

  function computePeaks(buffer, bins = 900) {
    const ch0 = buffer.getChannelData(0);
    const ch1 = buffer.numberOfChannels > 1 ? buffer.getChannelData(1) : ch0;
    const total = ch0.length;
    const mins = new Float32Array(bins);
    const maxs = new Float32Array(bins);
    const step = total / bins;
    for (let i = 0; i < bins; i++) {
      const a = Math.floor(i * step);
      const b = Math.min(total, Math.floor((i + 1) * step));
      let mn = 0, mx = 0;
      for (let j = a; j < b; j++) {
        const v = 0.5 * (ch0[j] + ch1[j]);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      mins[i] = mn;
      maxs[i] = mx;
    }
    return { mins, maxs };
  }

  function drawWaveform(canvas, peaks, color, isFocused) {
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, Math.round(rect.width * dpr));
    const h = Math.max(120, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    // Center line & shared scale grid
    const mid = h / 2;
    ctx.strokeStyle = isFocused ? "#b8dfd8" : "#e3ece8";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    if (peaks) {
      const bins = peaks.mins.length;
      const scaleY = (h * 0.46) / Math.max(yScaleMax, 1e-4);
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(1, dpr * 0.9);
      ctx.beginPath();
      for (let i = 0; i < bins; i++) {
        const x = (i / (bins - 1)) * w;
        const yTop = mid - peaks.maxs[i] * scaleY;
        const yBot = mid - peaks.mins[i] * scaleY;
        ctx.moveTo(x, yTop);
        ctx.lineTo(x, yBot);
      }
      ctx.stroke();
    }

    // Playhead cursor
    if (durationS > 0) {
      const frac = Math.min(1, Math.max(0, currentTime() / durationS));
      const px = frac * w;
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 2 * dpr;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
    }
  }

  function drawAllWaveforms() {
    const sel = currentSelected();
    drawWaveform(cleanCanvas, cleanEntry ? peaksCache[cleanEntry.filename] : null, "#0b7a71", listenMode === "clean");
    drawWaveform(noisyCanvas, sel ? peaksCache[sel.filename] : null, "#b45309", listenMode === "noisy");
    timeReadout.textContent = `${currentTime().toFixed(2)} / ${durationS.toFixed(2)} s`;
  }

  function renderSidebar() {
    const byScenario = {};
    for (const e of noisyEntries) {
      (byScenario[e.scenario] = byScenario[e.scenario] || []).push(e);
    }
    let html = "";
    let passCnt = 0, failCnt = 0;
    for (const e of noisyEntries) {
      const r = reviews[e.id];
      if (r && r.status === "Pass") passCnt++;
      if (r && r.status === "Fail") failCnt++;
    }
    summaryStats.textContent = `${passCnt} Pass · ${failCnt} Fail · ${noisyEntries.length} total`;

    for (const sc of SCENARIO_ORDER) {
      const list = byScenario[sc] || [];
      if (!list.length) continue;
      html += `<div class="scenario-group"><div class="scenario-title">${list[0].scenario_label}</div>`;
      for (const item of list) {
        const rev = reviews[item.id] || {};
        const status = rev.status || "Pending";
        const activeCls = item.id === selectedId ? "active" : "";
        html += `<button class="rec-item ${activeCls}" data-id="${item.id}" type="button">
          <div>
            <div class="rec-name">${item.level.toUpperCase()} · ${item.snr_db} dB SNR</div>
            <div class="rec-meta">${item.filename} · peak ${item.peak.toFixed(3)}</div>
          </div>
          <span class="pill ${status}">${status}</span>
        </button>`;
      }
      html += `</div>`;
    }
    sidebarEl.innerHTML = html;
    sidebarEl.querySelectorAll(".rec-item").forEach((btn) => {
      btn.addEventListener("click", () => selectRecording(btn.dataset.id));
    });
  }

  function renderReviewFields() {
    const rev = reviews[selectedId] || { status: "", notes: "" };
    markPassBtn.classList.toggle("selected", rev.status === "Pass");
    markFailBtn.classList.toggle("selected", rev.status === "Fail");
    notesInput.value = rev.notes || "";
  }

  async function saveCurrentReview(statusOverride) {
    const sel = currentSelected();
    if (!sel) return;
    const prev = reviews[sel.id] || { status: "", notes: "" };
    const status = statusOverride !== undefined ? statusOverride : prev.status;
    const next = { status, notes: notesInput.value, filename: sel.filename, scenario: sel.scenario_label, level: sel.level, snr_db: sel.snr_db };
    reviews[sel.id] = next;
    try {
      localStorage.setItem("test_audio_reviews_v1", JSON.stringify(reviews));
    } catch (_) {}
    renderSidebar();
    renderReviewFields();
    try {
      const resp = await fetch("/api/reviews", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: sel.id, review: next }),
      });
      if (resp.ok) saveStatus.textContent = "Saved to test_audio/reviews.json.";
    } catch (_) {
      saveStatus.textContent = "Saved in browser storage.";
    }
  }

  async function selectRecording(id) {
    const wasPlaying = isPlaying;
    const pos = currentTime();
    if (isPlaying) pausePlayback();
    selectedId = id;
    const sel = currentSelected();
    noisyWaveTitle.innerHTML = `${sel.scenario_label} — ${sel.level} (${sel.snr_db} dB) (<code>${sel.filename}</code>)`;
    renderSidebar();
    renderReviewFields();

    const [cleanBuf, noisyBuf] = await Promise.all([
      ensureDecoded(cleanEntry.filename),
      ensureDecoded(sel.filename),
    ]);
    durationS = Math.min(cleanBuf.duration, noisyBuf.duration);
    if (!peaksCache[cleanEntry.filename]) peaksCache[cleanEntry.filename] = computePeaks(cleanBuf);
    if (!peaksCache[sel.filename]) peaksCache[sel.filename] = computePeaks(noisyBuf);
    drawAllWaveforms();

    if (wasPlaying) {
      await startPlayback(pos);
    }
  }

  function handleCanvasSeek(evt, canvas) {
    if (durationS <= 0) return;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (evt.clientX - rect.left) / rect.width));
    const targetSec = frac * durationS;
    if (isPlaying) {
      startPlayback(targetSec);
    } else {
      playOffset = targetSec;
      drawAllWaveforms();
    }
  }

  playPauseBtn.addEventListener("click", () => {
    if (isPlaying) pausePlayback();
    else startPlayback(playOffset);
  });

  stopBtn.addEventListener("click", () => {
    if (isPlaying) startPlayback(0);
    else {
      playOffset = 0;
      drawAllWaveforms();
    }
  });

  switchModeBtn.addEventListener("click", () => {
    listenMode = listenMode === "noisy" ? "clean" : "noisy";
    updateSwitchButton();
    updateGains();
    drawAllWaveforms();
  });

  loopToggle.addEventListener("change", () => {
    if (cleanSrc) cleanSrc.loop = loopToggle.checked;
    if (noisySrc) noisySrc.loop = loopToggle.checked;
  });

  cleanCanvas.addEventListener("click", (e) => handleCanvasSeek(e, cleanCanvas));
  noisyCanvas.addEventListener("click", (e) => handleCanvasSeek(e, noisyCanvas));

  markPassBtn.addEventListener("click", () => saveCurrentReview("Pass"));
  markFailBtn.addEventListener("click", () => saveCurrentReview("Fail"));
  clearMarkBtn.addEventListener("click", () => saveCurrentReview(""));
  notesInput.addEventListener("input", () => saveCurrentReview(undefined));

  window.addEventListener("keydown", (e) => {
    if (document.activeElement === notesInput) return;
    if (e.code === "Space") {
      e.preventDefault();
      playPauseBtn.click();
    } else if (e.key === "s" || e.key === "S") {
      e.preventDefault();
      switchModeBtn.click();
    }
  });

  window.addEventListener("resize", drawAllWaveforms);

  verifyPlayBtn.addEventListener("click", async () => {
    verifyBanner.style.display = "block";
    verifyBanner.className = "banner ok";
    verifyBanner.textContent = "Decoding & verifying all 13 WAV files in Web Audio…";
    const ctx = getAudioCtx();
    let ok = 0;
    const failed = [];
    for (const rec of manifest.recordings) {
      try {
        const buf = await ensureDecoded(rec.filename);
        if (buf.sampleRate === 48000 && buf.duration > 0) ok++;
        else failed.push(rec.filename);
      } catch (err) {
        failed.push(`${rec.filename} (${err.message})`);
      }
    }
    if (failed.length === 0) {
      verifyBanner.textContent = `Verified playable in browser Web Audio: ${ok}/${manifest.recordings.length} files (48 kHz, ${durationS.toFixed(2)} s).`;
    } else {
      verifyBanner.className = "banner";
      verifyBanner.textContent = `Failed files: ${failed.join(", ")}`;
    }
  });

  async function init() {
    const [mResp, rResp] = await Promise.all([fetch("/api/manifest"), fetch("/api/reviews")]);
    manifest = await mResp.json();
    const serverReviews = await rResp.json();
    try {
      const localRev = JSON.parse(localStorage.getItem("test_audio_reviews_v1") || "{}");
      reviews = { ...localRev, ...serverReviews };
    } catch (_) {
      reviews = serverReviews;
    }

    cleanEntry = manifest.recordings.find((r) => r.scenario === "clean");
    noisyEntries = manifest.recordings.filter((r) => r.scenario !== "clean");
    yScaleMax = Math.max(0.05, ...manifest.recordings.map((r) => r.peak));
    cleanScaleLabel.textContent = `Same vertical scale: ±${yScaleMax.toFixed(3)}`;
    noisyScaleLabel.textContent = `Same vertical scale: ±${yScaleMax.toFixed(3)}`;

    clipBanner.style.display = "block";
    if (manifest.anti_clip_applied) {
      clipBanner.className = "banner";
      clipBanner.textContent =
        `Anti-clipping scale applied equally to all ${manifest.recordings.length} files (including clean): ` +
        `peak before=${manifest.global_peak_before_scale}, shared scale=${manifest.shared_scale} (${manifest.shared_attenuation_db} dB).`;
    } else {
      clipBanner.className = "banner ok";
      clipBanner.textContent =
        `No clipping occurred (max peak across all ${manifest.recordings.length} files = ${manifest.global_peak_before_scale}). Clean volume untouched (1.000×).`;
    }

    updateSwitchButton();
    if (noisyEntries.length) {
      await selectRecording(noisyEntries[0].id);
    }
  }

  init();
})();
</script>
</body>
</html>
"""


def create_handler(audio_dir: Path):
    """Build a request handler bound to `audio_dir` without global state."""
    manifest_path = audio_dir / "manifest.json"
    reviews_path = audio_dir / "reviews.json"

    def read_reviews() -> dict[str, Any]:
        if reviews_path.exists():
            return json.loads(reviews_path.read_text(encoding="utf-8"))
        return {}

    def write_reviews(data: dict[str, Any]) -> None:
        reviews_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def build_csv_bytes() -> bytes:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        reviews = read_reviews()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "filename", "scenario", "level", "snr_db", "peak", "rms", "status", "notes"])
        for rec in manifest.get("recordings", []):
            if rec.get("scenario") == "clean":
                continue
            rev = reviews.get(rec["id"], {})
            notes = str(rev.get("notes", ""))
            if notes.startswith(("=", "+", "-", "@")):
                notes = "'" + notes
            writer.writerow(
                [
                    rec["id"],
                    rec["filename"],
                    rec["scenario_label"],
                    rec["level"],
                    rec["snr_db"],
                    rec["peak"],
                    rec["rms"],
                    rev.get("status", "Pending") or "Pending",
                    notes,
                ]
            )
        return buf.getvalue().encode("utf-8")

    class TestAudioHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                self._send_bytes(HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/api/manifest":
                if not manifest_path.exists():
                    self._send_bytes(b'{"error":"manifest missing"}', "application/json", HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(manifest_path.read_bytes(), "application/json; charset=utf-8")
                return
            if path == "/api/reviews":
                self._send_bytes(json.dumps(read_reviews()).encode("utf-8"), "application/json; charset=utf-8")
                return
            if path == "/api/export.csv":
                self._send_bytes(
                    build_csv_bytes(),
                    "text/csv; charset=utf-8",
                    extra_headers={"Content-Disposition": 'attachment; filename="test_audio_reviews.csv"'},
                )
                return
            if path.startswith("/audio/"):
                name = path[len("/audio/") :]
                if not re.fullmatch(r"[A-Za-z0-9_.-]+\.wav", name):
                    self._send_bytes(b"Invalid filename", "text/plain", HTTPStatus.BAD_REQUEST)
                    return
                wav_path = audio_dir / name
                if not wav_path.exists():
                    self._send_bytes(b"Not found", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                raw = wav_path.read_bytes()
                size = len(raw)
                range_hdr = self.headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    spec = range_hdr[len("bytes=") :].strip()
                    start_s, _, end_s = spec.partition("-")
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else size - 1
                    end = min(end, size - 1)
                    if start > end or start >= size:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    chunk = raw[start : end + 1]
                    self._send_bytes(
                        chunk,
                        "audio/wav",
                        HTTPStatus.PARTIAL_CONTENT,
                        {"Accept-Ranges": "bytes", "Content-Range": f"bytes {start}-{end}/{size}"},
                    )
                    return
                self._send_bytes(raw, "audio/wav", HTTPStatus.OK, {"Accept-Ranges": "bytes"})
                return
            self._send_bytes(b"Not found", "text/plain", HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = unquote(urlparse(self.path).path)
            if path != "/api/reviews":
                self._send_bytes(b"Not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            rec_id = str(payload.get("id", "")).strip()
            review = payload.get("review", {})
            if not rec_id or not isinstance(review, dict):
                self._send_bytes(b'{"error":"invalid payload"}', "application/json", HTTPStatus.BAD_REQUEST)
                return
            data = read_reviews()
            data[rec_id] = review
            write_reviews(data)
            self._send_bytes(b'{"ok":true}', "application/json")

        def log_message(self, format: str, *args: Any) -> None:
            return

    return TestAudioHandler


def create_server(
    audio_dir: str | Path = DEFAULT_AUDIO_DIR,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Instantiate the offline test_audio HTTP server."""
    handler = create_handler(Path(audio_dir))
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the offline 48 kHz A/B audio test web page")
    parser.add_argument("--dir", default=str(DEFAULT_AUDIO_DIR), help="Directory containing manifest.json & WAVs")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default 8765)")
    args = parser.parse_args()

    srv = create_server(args.dir, host=args.host, port=args.port)
    actual_port = srv.server_address[1]
    print(f"Offline Audio A/B Test Bench running at http://{args.host}:{actual_port}/ (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()


if __name__ == "__main__":
    main()
