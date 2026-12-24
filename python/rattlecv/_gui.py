"""RattleCV branded highgui counterpart: verified-BMP WebGUI + TrueColor terminal preview.

Zero third-party GUI dependencies (uses Python stdlib http.server + verified Rattle encode_bmp/resize).
Works natively on Linux, WSL2, macOS, Windows, and headless SSH servers via port forwarding.
"""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ._imgproc import encode_bmp
from ._resize import resize


def _import_numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("rattlecv GUI requires numpy") from exc
    return np


def _find_logo_bytes() -> bytes | None:
    here = Path(__file__).resolve()
    candidates = [
        here.parent / "_assets" / "rattlecv-shrimp.png",
        here.parents[2] / "docs" / "assets" / "rattlecv-shrimp.png",
    ]
    for path in candidates:
        if path.is_file():
            try:
                return path.read_bytes()
            except OSError:
                continue
    return None


_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RattleCV · Verified Vision Viewer</title>
<style>
  :root {
    --paper: #F7F6F2;
    --surface: #FFFFFF;
    --border: #E5E2D9;
    --border-strong: #D4CFC3;
    --ink: #18181B;
    --muted: #52525B;
    --teal: #0F766E;
    --teal-soft: rgba(15, 118, 110, 0.10);
    --accent: #C2410C;
    --radius: 10px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background-color: var(--paper);
    background-image: radial-gradient(#DDD9CE 1px, transparent 1px);
    background-size: 20px 20px;
    color: var(--ink);
    font-family: var(--sans);
    min-height: 100vh;
  }
  header {
    position: sticky;
    top: 0;
    z-index: 20;
    height: 56px;
    padding: 0 20px;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }
  .brand img {
    width: 30px;
    height: 30px;
    image-rendering: pixelated;
    border-radius: 6px;
    background: var(--paper);
    border: 1px solid var(--border);
    padding: 2px;
  }
  .brand-title {
    font-weight: 700;
    font-size: 16px;
    letter-spacing: -0.02em;
    color: var(--ink);
  }
  .brand-title span { color: var(--teal); }
  .brand-tagline {
    font-size: 12px;
    color: var(--muted);
    border-left: 1px solid var(--border-strong);
    padding-left: 10px;
    white-space: nowrap;
  }
  .toolbar {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--mono);
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--teal-soft);
    color: var(--teal);
    border: 1px solid rgba(15, 118, 110, 0.22);
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--teal);
  }
  .dot.offline { background: var(--accent); }
  .btn-group {
    display: inline-flex;
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    overflow: hidden;
    background: var(--surface);
  }
  .btn {
    border: 0;
    background: transparent;
    color: var(--muted);
    font-family: var(--sans);
    font-size: 12px;
    font-weight: 500;
    padding: 5px 10px;
    cursor: pointer;
    transition: background 0.12s, color 0.12s;
  }
  .btn:hover { background: var(--paper); color: var(--ink); }
  .btn.active { background: var(--teal); color: #FFFFFF; }
  main {
    max-width: 1520px;
    margin: 0 auto;
    padding: 20px;
  }
  .empty {
    background: var(--surface);
    border: 1px dashed var(--border-strong);
    border-radius: var(--radius);
    padding: 48px 24px;
    text-align: center;
    color: var(--muted);
  }
  .empty code {
    font-family: var(--mono);
    background: var(--paper);
    padding: 2px 6px;
    border-radius: 4px;
    color: var(--teal);
  }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
    gap: 18px;
    align-items: start;
  }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: 0 1px 3px rgba(24, 24, 27, 0.04);
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }
  .card-head {
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .card-title {
    font-weight: 600;
    font-size: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .badge {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    background: var(--paper);
    border: 1px solid var(--border);
    padding: 2px 7px;
    border-radius: 5px;
  }
  .badge-proved {
    color: var(--teal);
    background: var(--teal-soft);
    border-color: rgba(15, 118, 110, 0.25);
  }
  .viewport-wrap {
    position: relative;
    padding: 14px;
    background: #FBFAF7;
    display: flex;
    justify-content: center;
    align-items: center;
    overflow: auto;
    min-height: 180px;
  }
  /* Subtle RattleCV corner registration brackets */
  .frame-box {
    position: relative;
    display: inline-block;
    line-height: 0;
    padding: 4px;
  }
  .frame-box::before, .frame-box::after,
  .frame-corners::before, .frame-corners::after {
    content: "";
    position: absolute;
    width: 10px;
    height: 10px;
    border-color: var(--teal);
    border-style: solid;
    pointer-events: none;
    opacity: 0.72;
  }
  .frame-box::before { top: 0; left: 0; border-width: 2px 0 0 2px; }
  .frame-box::after { top: 0; right: 0; border-width: 2px 2px 0 0; }
  .frame-corners::before { bottom: 0; left: 0; border-width: 0 0 2px 2px; }
  .frame-corners::after { bottom: 0; right: 0; border-width: 0 2px 2px 0; }
  .frame-img {
    display: block;
    background: #18181B;
    cursor: crosshair;
  }
  .fit-mode .frame-img {
    max-width: 100%;
    max-height: 68vh;
    width: auto;
    height: auto;
  }
  .pixel-mode .frame-img {
    image-rendering: pixelated;
  }
  .card-foot {
    padding: 8px 14px;
    border-top: 1px solid var(--border);
    background: var(--surface);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }
  .probe {
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }
  .swatch {
    width: 12px;
    height: 12px;
    border-radius: 3px;
    border: 1px solid var(--border-strong);
    display: inline-block;
    background: transparent;
  }
  .dl-link {
    color: var(--teal);
    text-decoration: none;
    font-weight: 600;
  }
  .dl-link:hover { text-decoration: underline; }
  .trackbars {
    border-top: 1px solid var(--border);
    padding: 10px 14px 12px;
    background: #FCFCFA;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .tb-row {
    display: grid;
    grid-template-columns: 120px 1fr 48px;
    align-items: center;
    gap: 10px;
    font-size: 12px;
  }
  .tb-name {
    font-family: var(--mono);
    color: var(--ink);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .tb-row input[type="range"] {
    width: 100%;
    accent-color: var(--teal);
    cursor: pointer;
  }
  .tb-val {
    font-family: var(--mono);
    text-align: right;
    color: var(--teal);
    font-weight: 600;
  }
  /* Compare mode */
  .compare-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }
  .compare-bar {
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    font-size: 12px;
  }
  .compare-bar select {
    font-family: var(--mono);
    font-size: 12px;
    padding: 4px 8px;
    border-radius: 6px;
    border: 1px solid var(--border-strong);
    background: var(--paper);
  }
  .compare-stage {
    position: relative;
    padding: 18px;
    background: #FBFAF7;
    display: flex;
    justify-content: center;
  }
  .split-box {
    position: relative;
    display: inline-block;
    user-select: none;
    line-height: 0;
  }
  .split-box img {
    display: block;
    max-width: 100%;
    max-height: 70vh;
  }
  .split-top {
    position: absolute;
    inset: 0;
    overflow: hidden;
  }
  .split-divider {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: var(--teal);
    pointer-events: none;
  }
  .split-slider {
    width: 100%;
    margin: 0;
    accent-color: var(--teal);
  }
  .kbd-hint {
    margin-top: 16px;
    text-align: center;
    font-size: 11px;
    color: var(--muted);
    font-family: var(--mono);
  }
  kbd {
    background: var(--surface);
    border: 1px solid var(--border-strong);
    border-radius: 4px;
    padding: 1px 5px;
    font-family: var(--mono);
    font-size: 11px;
  }
</style>
</head>
<body class="fit-mode">
  <header>
    <div class="brand">
      <img src="/logo.png" alt="RattleCV" onerror="this.style.display='none'" />
      <div class="brand-title">Rattle<span>CV</span></div>
      <div class="brand-tagline">See it. Box it. Prove it.</div>
    </div>
    <div class="toolbar">
      <div class="btn-group" role="group" aria-label="View mode">
        <button id="btnGrid" class="btn active" onclick="setLayout('grid')">Grid</button>
        <button id="btnCompare" class="btn" onclick="setLayout('compare')">Compare</button>
      </div>
      <div class="btn-group" role="group" aria-label="Zoom mode">
        <button id="btnFit" class="btn active" onclick="setZoom('fit')">Fit</button>
        <button id="btnPixel" class="btn" onclick="setZoom('pixel')">1:1 Pixel</button>
      </div>
      <div class="pill" id="statusPill"><span class="dot" id="statusDot"></span><span id="statusText">Connecting...</span></div>
    </div>
  </header>

  <main>
    <div id="app"></div>
    <div class="kbd-hint">
      Frames encoded by verified Rattle <code>encode_bmp</code> &middot; Hover image for live <code>(x, y) RGB</code> &middot; Press keys (e.g. <kbd>q</kbd>, <kbd>Space</kbd>, <kbd>Esc</kbd>) to send to <code>wait_key()</code>
    </div>
  </main>

<script>
const state = {
  layout: 'grid',
  zoom: 'fit',
  windows: {},
  order: [],
  versions: {},
  canvases: {},
  compareA: '',
  compareB: '',
  splitPct: 50,
};

function setLayout(mode) {
  state.layout = mode;
  document.getElementById('btnGrid').classList.toggle('active', mode === 'grid');
  document.getElementById('btnCompare').classList.toggle('active', mode === 'compare');
  renderAll(true);
}

function setZoom(mode) {
  state.zoom = mode;
  document.body.classList.toggle('fit-mode', mode === 'fit');
  document.body.classList.toggle('pixel-mode', mode === 'pixel');
  document.getElementById('btnFit').classList.toggle('active', mode === 'fit');
  document.getElementById('btnPixel').classList.toggle('active', mode === 'pixel');
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function loadCanvasForProbe(name, imgEl) {
  try {
    const c = document.createElement('canvas');
    c.width = imgEl.naturalWidth;
    c.height = imgEl.naturalHeight;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(imgEl, 0, 0);
    state.canvases[name] = { c, ctx };
  } catch (_) {}
}

function onImgMove(name, ev) {
  const img = ev.currentTarget;
  const probe = document.getElementById('probe-' + encodeURIComponent(name));
  const swatch = document.getElementById('swatch-' + encodeURIComponent(name));
  if (!probe || !img.naturalWidth || !img.naturalHeight) return;
  const rect = img.getBoundingClientRect();
  const x = Math.min(img.naturalWidth - 1, Math.max(0, Math.floor((ev.clientX - rect.left) * img.naturalWidth / rect.width)));
  const y = Math.min(img.naturalHeight - 1, Math.max(0, Math.floor((ev.clientY - rect.top) * img.naturalHeight / rect.height)));
  const entry = state.canvases[name];
  if (entry) {
    const d = entry.ctx.getImageData(x, y, 1, 1).data;
    const hex = '#' + [d[0], d[1], d[2]].map(v => v.toString(16).padStart(2, '0')).join('').toUpperCase();
    probe.textContent = `(${x}, ${y}) RGB(${d[0]}, ${d[1]}, ${d[2]}) ${hex}`;
    if (swatch) swatch.style.backgroundColor = hex;
  } else {
    probe.textContent = `(${x}, ${y})`;
  }
}

let tbTimers = {};
function postTrackbar(winname, tbName, val, immediate) {
  const key = winname + '::' + tbName;
  const valEl = document.getElementById('tbval-' + encodeURIComponent(key));
  if (valEl) valEl.textContent = String(val);
  const send = () => {
    fetch('/api/trackbar', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ window: winname, name: tbName, value: Number(val) }),
    }).then(() => pollOnce()).catch(() => {});
  };
  clearTimeout(tbTimers[key]);
  if (immediate) {
    send();
  } else {
    tbTimers[key] = setTimeout(send, 45);
  }
}

function renderGrid() {
  const app = document.getElementById('app');
  if (state.order.length === 0) {
    app.innerHTML = `<div class="empty">Waiting for frames&hellip; Call <code>rattlecv.imshow("window", img)</code> from Python.</div>`;
    return;
  }
  const existingGrid = app.querySelector('.grid');
  const currentNames = state.order.join('\0');
  if (!existingGrid || existingGrid.dataset.names !== currentNames) {
    const grid = document.createElement('div');
    grid.className = 'grid';
    grid.dataset.names = currentNames;
    for (const name of state.order) {
      const w = state.windows[name];
      const enc = encodeURIComponent(name);
      const card = document.createElement('section');
      card.className = 'card';
      card.id = 'card-' + enc;
      const metaHtml = w.meta ? `<span class="badge badge-proved">${escapeHtml(w.meta)}</span>` : `<span class="badge badge-proved">proved = True</span>`;
      card.innerHTML = `
        <div class="card-head">
          <div class="card-title">
            <span>${escapeHtml(name)}</span>
            <span class="badge" id="dim-${enc}">${w.width}&times;${w.height} &middot; ${w.channels === 1 ? 'GRAY' : 'RGB'}</span>
          </div>
          ${metaHtml}
        </div>
        <div class="viewport-wrap">
          <div class="frame-box">
            <div class="frame-corners"></div>
            <img class="frame-img" id="img-${enc}" alt="${escapeHtml(name)}" />
          </div>
        </div>
        <div class="card-foot">
          <span class="probe"><span class="swatch" id="swatch-${enc}"></span><span id="probe-${enc}">Hover to inspect pixels</span></span>
          <a class="dl-link" id="dl-${enc}" href="/img/${enc}.bmp?v=${w.version}" download="${escapeHtml(name)}.bmp">BMP &darr;</a>
        </div>
        <div class="trackbars" id="tbs-${enc}" style="display:none"></div>
      `;
      grid.appendChild(card);
    }
    app.innerHTML = '';
    app.appendChild(grid);
    for (const name of state.order) {
      const enc = encodeURIComponent(name);
      const imgEl = document.getElementById('img-' + enc);
      imgEl.addEventListener('mousemove', (ev) => onImgMove(name, ev));
      imgEl.addEventListener('load', () => loadCanvasForProbe(name, imgEl));
    }
    state.versions = {};
  }

  for (const name of state.order) {
    const w = state.windows[name];
    const enc = encodeURIComponent(name);
    const dimEl = document.getElementById('dim-' + enc);
    if (dimEl) dimEl.innerHTML = `${w.width}&times;${w.height} &middot; ${w.channels === 1 ? 'GRAY' : 'RGB'}`;
    if (state.versions[name] !== w.version) {
      state.versions[name] = w.version;
      const url = `/img/${enc}.bmp?v=${w.version}`;
      const imgEl = document.getElementById('img-' + enc);
      const dlEl = document.getElementById('dl-' + enc);
      if (imgEl) imgEl.src = url;
      if (dlEl) dlEl.href = url;
    }
    const tbsEl = document.getElementById('tbs-' + enc);
    if (tbsEl) {
      const tbs = w.trackbars || [];
      if (tbs.length === 0) {
        tbsEl.style.display = 'none';
      } else {
        tbsEl.style.display = 'flex';
        const tbSig = tbs.map(t => `${t.name}:${t.max}`).join('|');
        if (tbsEl.dataset.sig !== tbSig) {
          tbsEl.dataset.sig = tbSig;
          tbsEl.innerHTML = tbs.map(t => {
            const k = encodeURIComponent(name + '::' + t.name);
            return `<div class="tb-row">
              <span class="tb-name" title="${escapeHtml(t.name)}">${escapeHtml(t.name)}</span>
              <input type="range" min="0" max="${t.max}" value="${t.value}"
                oninput="postTrackbar(${JSON.stringify(name)}, ${JSON.stringify(t.name)}, this.value, false)"
                onchange="postTrackbar(${JSON.stringify(name)}, ${JSON.stringify(t.name)}, this.value, true)" />
              <span class="tb-val" id="tbval-${k}">${t.value}</span>
            </div>`;
          }).join('');
        }
      }
    }
  }
}

function renderCompare() {
  const app = document.getElementById('app');
  if (state.order.length < 2) {
    app.innerHTML = `<div class="empty">Open at least 2 windows with <code>rattlecv.imshow()</code> to use side-by-side Split Compare.</div>`;
    return;
  }
  if (!state.windows[state.compareA]) state.compareA = state.order[0];
  if (!state.windows[state.compareB]) state.compareB = state.order[1];
  const wA = state.windows[state.compareA];
  const wB = state.windows[state.compareB];
  const urlA = `/img/${encodeURIComponent(state.compareA)}.bmp?v=${wA.version}`;
  const urlB = `/img/${encodeURIComponent(state.compareB)}.bmp?v=${wB.version}`;
  const optsA = state.order.map(n => `<option value="${escapeHtml(n)}" ${n === state.compareA ? 'selected' : ''}>${escapeHtml(n)}</option>`).join('');
  const optsB = state.order.map(n => `<option value="${escapeHtml(n)}" ${n === state.compareB ? 'selected' : ''}>${escapeHtml(n)}</option>`).join('');

  app.innerHTML = `
    <div class="compare-panel">
      <div class="compare-bar">
        <strong>Left (A):</strong> <select onchange="state.compareA=this.value; renderCompare()">${optsA}</select>
        <strong>Right (B):</strong> <select onchange="state.compareB=this.value; renderCompare()">${optsB}</select>
        <span style="margin-left:auto;font-family:var(--mono);color:var(--muted)">Split: <span id="splitReadout">${state.splitPct}%</span></span>
      </div>
      <div class="compare-stage">
        <div class="split-box">
          <img src="${urlB}" alt="${escapeHtml(state.compareB)}" />
          <div class="split-top" id="splitTop" style="clip-path: inset(0 ${100 - state.splitPct}% 0 0);">
            <img src="${urlA}" alt="${escapeHtml(state.compareA)}" />
          </div>
          <div class="split-divider" id="splitDiv" style="left: ${state.splitPct}%;"></div>
        </div>
      </div>
      <div style="padding: 8px 16px 14px;">
        <input class="split-slider" type="range" min="0" max="100" value="${state.splitPct}"
          oninput="state.splitPct=Number(this.value); document.getElementById('splitTop').style.clipPath='inset(0 '+(100-state.splitPct)+'% 0 0)'; document.getElementById('splitDiv').style.left=state.splitPct+'%'; document.getElementById('splitReadout').textContent=state.splitPct+'%';" />
      </div>
    </div>
  `;
}

function renderAll(force) {
  if (force) state.versions = {};
  if (state.layout === 'compare') {
    renderCompare();
  } else {
    renderGrid();
  }
}

async function pollOnce() {
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    state.windows = data.windows || {};
    state.order = data.order || [];
    document.getElementById('statusDot').classList.remove('offline');
    const n = state.order.length;
    document.getElementById('statusText').textContent = `Live · ${n} window${n === 1 ? '' : 's'}`;
    renderAll(false);
  } catch (_) {
    document.getElementById('statusDot').classList.add('offline');
    document.getElementById('statusText').textContent = 'Disconnected';
  }
}

document.addEventListener('keydown', (ev) => {
  if (ev.target && (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT')) return;
  let code = -1;
  if (ev.key === 'Escape') code = 27;
  else if (ev.key === 'Enter') code = 13;
  else if (ev.key === ' ') code = 32;
  else if (ev.key.length === 1) code = ev.key.charCodeAt(0) & 0xFF;
  if (code >= 0) {
    fetch('/api/key', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ key: code }),
    }).catch(() => {});
  }
});

pollOnce();
setInterval(pollOnce, 250);
</script>
</body>
</html>
"""


class _WindowEntry:
    __slots__ = ("name", "bmp", "width", "height", "channels", "meta", "version", "updated_at")

    def __init__(self, name: str, bmp: bytes, width: int, height: int, channels: int, meta: str, version: int):
        self.name = name
        self.bmp = bmp
        self.width = width
        self.height = height
        self.channels = channels
        self.meta = meta
        self.version = version
        self.updated_at = time.time()


class _TrackbarEntry:
    __slots__ = ("name", "value", "max_value", "on_change")

    def __init__(self, name: str, value: int, max_value: int, on_change):
        self.name = name
        self.value = value
        self.max_value = max_value
        self.on_change = on_change


class _ViewerState:
    def __init__(self):
        self.lock = threading.Lock()
        self.windows: dict[str, _WindowEntry] = {}
        self.order: list[str] = []
        self.trackbars: dict[str, dict[str, _TrackbarEntry]] = {}
        self.keys: queue.Queue[int] = queue.Queue()
        self.logo_bytes: bytes | None = _find_logo_bytes()
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.url: str | None = None
        self.announced = False

    def ensure_started(self, host: str = "127.0.0.1", port: int = 0, open_browser: bool = False) -> str:
        with self.lock:
            if self.server is not None and self.url is not None:
                return self.url

            viewer = self

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK):
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)

                def do_GET(self):
                    parsed = urllib.parse.urlparse(self.path)
                    path = parsed.path
                    if path == "/" or path == "/index.html":
                        self._send_bytes(_HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
                        return
                    if path == "/logo.png":
                        if viewer.logo_bytes is not None:
                            self._send_bytes(viewer.logo_bytes, "image/png")
                        else:
                            self._send_bytes(b"", "text/plain", HTTPStatus.NOT_FOUND)
                        return
                    if path == "/api/state":
                        with viewer.lock:
                            win_json = {}
                            for name in viewer.order:
                                w = viewer.windows[name]
                                tbs = [
                                    {"name": tb.name, "value": tb.value, "max": tb.max_value}
                                    for tb in viewer.trackbars.get(name, {}).values()
                                ]
                                win_json[name] = {
                                    "width": w.width,
                                    "height": w.height,
                                    "channels": w.channels,
                                    "meta": w.meta,
                                    "version": w.version,
                                    "trackbars": tbs,
                                }
                            payload = json.dumps({"order": list(viewer.order), "windows": win_json}).encode("utf-8")
                        self._send_bytes(payload, "application/json; charset=utf-8")
                        return
                    if path.startswith("/img/") and path.endswith(".bmp"):
                        winname = urllib.parse.unquote(path[len("/img/") : -len(".bmp")])
                        with viewer.lock:
                            entry = viewer.windows.get(winname)
                            bmp = entry.bmp if entry is not None else None
                        if bmp is None:
                            self._send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                        else:
                            self._send_bytes(bmp, "image/bmp")
                        return
                    self._send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

                def do_POST(self):
                    parsed = urllib.parse.urlparse(self.path)
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
                    try:
                        data = json.loads(raw.decode("utf-8"))
                    except Exception:
                        self._send_bytes(b'{"ok":false}', "application/json", HTTPStatus.BAD_REQUEST)
                        return

                    if parsed.path == "/api/key":
                        key = int(data.get("key", -1))
                        if 0 <= key <= 255:
                            viewer.keys.put(key)
                        self._send_bytes(b'{"ok":true}', "application/json")
                        return

                    if parsed.path == "/api/trackbar":
                        winname = str(data.get("window", ""))
                        tb_name = str(data.get("name", ""))
                        val = int(data.get("value", 0))
                        cb = None
                        clamped = 0
                        with viewer.lock:
                            tb = viewer.trackbars.get(winname, {}).get(tb_name)
                            if tb is not None:
                                clamped = max(0, min(tb.max_value, val))
                                tb.value = clamped
                                cb = tb.on_change
                        if cb is not None:
                            try:
                                cb(clamped)
                            except Exception:
                                pass
                        self._send_bytes(json.dumps({"ok": True, "value": clamped}).encode("utf-8"), "application/json")
                        return

                    self._send_bytes(b'{"ok":false}', "application/json", HTTPStatus.NOT_FOUND)

            srv = ThreadingHTTPServer((host, int(port)), _Handler)
            srv.daemon_threads = True
            actual_host, actual_port = srv.server_address[:2]
            url = f"http://{actual_host}:{actual_port}/"
            th = threading.Thread(target=srv.serve_forever, name="rattlecv-gui", daemon=True)
            th.start()
            self.server = srv
            self.thread = th
            self.url = url
            if not self.announced:
                self.announced = True
                print(f"[RattleCV GUI] Viewer running at {url}", flush=True)
            if open_browser:
                try:
                    webbrowser.open(url)
                except Exception:
                    pass
            return url

    def shutdown(self):
        with self.lock:
            srv = self.server
            self.server = None
            self.thread = None
            self.url = None
            self.announced = False
            self.windows.clear()
            self.order.clear()
            self.trackbars.clear()
            while not self.keys.empty():
                try:
                    self.keys.get_nowait()
                except queue.Empty:
                    break
        if srv is not None:
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass


_VIEWER = _ViewerState()


def imshow(winname, image, *, meta=None, host="127.0.0.1", port=0, open_browser=False, worker=None):
    """Display a uint8 HW (gray) or HWC3 (RGB) image in the RattleCV branded WebGUI.

    Frames are encoded by the formally verified Rattle ``encode_bmp`` kernel.
    Returns the local viewer URL (e.g. ``http://127.0.0.1:<port>/``).
    """
    np = _import_numpy()
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError("imshow expects a uint8 image")
    if arr.ndim == 2:
        h, w = arr.shape
        ch = 1
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, ch = arr.shape
        rgb = np.ascontiguousarray(arr)
    else:
        raise ValueError("imshow expects shape (H, W) or (H, W, 3)")
    bmp = encode_bmp(rgb, worker=worker)
    name = str(winname)
    meta_str = "" if meta is None else str(meta)
    with _VIEWER.lock:
        prev = _VIEWER.windows.get(name)
        ver = 1 if prev is None else prev.version + 1
        _VIEWER.windows[name] = _WindowEntry(name, bmp, int(w), int(h), int(ch), meta_str, ver)
        if name not in _VIEWER.order:
            _VIEWER.order.append(name)
    return _VIEWER.ensure_started(host=host, port=port, open_browser=open_browser)


def create_trackbar(trackbar_name, winname, value, count, on_change=None):
    """Attach an interactive slider to a RattleCV GUI window (OpenCV createTrackbar counterpart)."""
    max_val = max(0, int(count))
    val = max(0, min(max_val, int(value)))
    wname = str(winname)
    tname = str(trackbar_name)
    with _VIEWER.lock:
        _VIEWER.trackbars.setdefault(wname, {})[tname] = _TrackbarEntry(tname, val, max_val, on_change)
    return val


def get_trackbar_pos(trackbar_name, winname):
    """Return the current integer value of a RattleCV GUI trackbar."""
    with _VIEWER.lock:
        tb = _VIEWER.trackbars.get(str(winname), {}).get(str(trackbar_name))
        if tb is None:
            raise KeyError(f"trackbar {trackbar_name!r} not found on window {winname!r}")
        return tb.value


def set_trackbar_pos(trackbar_name, winname, pos):
    """Update a RattleCV GUI trackbar value programmatically."""
    with _VIEWER.lock:
        tb = _VIEWER.trackbars.get(str(winname), {}).get(str(trackbar_name))
        if tb is None:
            raise KeyError(f"trackbar {trackbar_name!r} not found on window {winname!r}")
        tb.value = max(0, min(tb.max_value, int(pos)))
        return tb.value


def wait_key(delay=0):
    """Wait for a key press captured in the RattleCV WebGUI.

    ``delay <= 0`` waits indefinitely until a key arrives (or Ctrl-C).
    ``delay > 0`` waits up to ``delay`` milliseconds and returns ``-1`` on timeout.
    """
    ms = int(delay)
    try:
        if ms <= 0:
            return int(_VIEWER.keys.get(block=True))
        return int(_VIEWER.keys.get(block=True, timeout=ms / 1000.0))
    except queue.Empty:
        return -1


def destroy_window(winname):
    """Close a single window in the RattleCV WebGUI."""
    name = str(winname)
    with _VIEWER.lock:
        _VIEWER.windows.pop(name, None)
        _VIEWER.trackbars.pop(name, None)
        if name in _VIEWER.order:
            _VIEWER.order.remove(name)


def destroy_all_windows():
    """Close all windows and shut down the local RattleCV WebGUI server."""
    _VIEWER.shutdown()


def term_show(image, width=64, *, worker=None):
    """Render a uint8 HW/HWC3 image to an ANSI 24-bit TrueColor half-block string for terminals.

    Downscaling uses the formally verified Rattle ``resize`` kernel.
    """
    np = _import_numpy()
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        raise ValueError("term_show expects a uint8 image")
    if arr.ndim == 2:
        h, w = arr.shape
        rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w = arr.shape[:2]
        rgb = np.ascontiguousarray(arr)
    else:
        raise ValueError("term_show expects shape (H, W) or (H, W, 3)")
    tw = max(1, min(int(width), w))
    th = max(2, int(round(h * (tw / float(w)))))
    if th % 2 != 0:
        th += 1
    small = resize(rgb, (tw, th), interpolation="bilinear", worker=worker)
    lines = []
    for y in range(0, th, 2):
        row_parts = []
        top = small[y]
        bot = small[y + 1]
        for x in range(tw):
            tr, tg, tb = int(top[x, 0]), int(top[x, 1]), int(top[x, 2])
            br, bg, bb = int(bot[x, 0]), int(bot[x, 1]), int(bot[x, 2])
            row_parts.append(f"\x1b[38;2;{tr};{tg};{tb}m\x1b[48;2;{br};{bg};{bb}m\u2580")
        row_parts.append("\x1b[0m")
        lines.append("".join(row_parts))
    return "\n".join(lines)
