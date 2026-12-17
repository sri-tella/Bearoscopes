"""Build the GitHub-Pages-ready Live WebGL SEM Execution Telemetry Viewer in docs/.

Uses the exact Three.js/WebGL physics engine from ``sem-patch-mlp:sem_env/standalone_sem.html``
and drives it directly from real ``trace.jsonl`` + ``telemetry.json`` execution telemetry.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
RUNS = ROOT / "runs"

BRIDGE_SNIPPET = """
<script>
window.addEventListener("message", (ev) => {
  const d = ev.data;
  if (!d || d.__semBridge !== true) return;
  const reply = (ok, res, err) => ev.source.postMessage({ __semBridgeReply: true, id: d.id, ok, res, err }, "*");
  try {
    if (!window.semApi) return reply(false, null, "semApi not ready");
    if (d.cmd === "ping") return reply(true, { mode: window.semApi.mode, ready: true });
    if (d.cmd === "batch") {
      const out = {};
      if (d.configure) out.configure = window.semApi.configure(d.configure);
      if (d.stream !== undefined) out.stream = window.semApi.stream(d.stream);
      if (d.set) out.set = window.semApi.set(d.set);
      if (d.act) out.act = window.semApi.act(d.act);
      if (d.step) out.step = window.semApi.step(d.step);
      if (d.lines) out.lines = window.semApi.lines();
      if (d.readouts) out.readouts = window.semApi.readouts();
      if (d.metrics) out.metrics = window.semApi.metrics();
      if (d.get) out.get = window.semApi.get(d.get);
      return reply(true, out);
    }
    const fn = window.semApi[d.cmd];
    if (typeof fn !== "function") return reply(false, null, "unknown cmd: " + d.cmd);
    return reply(true, fn.apply(window.semApi, d.args || []));
  } catch (e) {
    return reply(false, null, String(e && e.stack ? e.stack : e));
  }
});
</script>
</body>
"""


def _extract_standalone_sem() -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    raw = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", "sem-patch-mlp:sem_env/standalone_sem.html"],
        text=True,
    )
    if "</body>" not in raw:
        raise RuntimeError("standalone_sem.html missing </body>")
    if (DOCS / "three.module.js").exists():
        raw = raw.replace(
            "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
            "./three.module.js",
        )
        raw = raw.replace(
            "script-src 'unsafe-inline'",
            "script-src 'self' 'unsafe-inline'",
        )
    patched = raw.replace("</body>", BRIDGE_SNIPPET, 1)
    out = DOCS / "standalone_sem.html"
    out.write_text(patched, encoding="utf-8")
    return out


def _load_default_runs(run_dirs: list[Path]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for rdir in run_dirs:
        tpath = rdir / "telemetry.json"
        jpath = rdir / "trace.jsonl"
        if not (tpath.exists() and jpath.exists()):
            continue
        tel = json.loads(tpath.read_text(encoding="utf-8"))
        trace = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        runs.append({"name": tel.get("challenge_id") or rdir.name, "telemetry": tel, "trace": trace})
    return runs


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Bearoscopes · WebGL SEM Execution Telemetry Viewer</title>
<style>
  :root {
    --bg: #f4f6f9;
    --surface: #ffffff;
    --surface-alt: #f8fafc;
    --border: #dce2ea;
    --text: #0f172a;
    --muted: #475569;
    --navy: #1e3a5f;
    --accent: #2563eb;
    --teal: #0f766e;
    --green: #15803d;
    --amber: #b45309;
    --red: #b91c1c;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
    line-height: 1.45;
  }
  .topbar {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 10px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .brand-mark {
    width: 30px; height: 30px; border-radius: 6px;
    background: var(--navy); color: #fff;
    display: grid; place-items: center; font-weight: 700; font-size: 13px;
  }
  .brand h1 { margin: 0; font-size: 15px; font-weight: 700; color: var(--navy); }
  .brand .sub { font-size: 11.5px; color: var(--muted); }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  select, button, .file-btn {
    font-family: inherit; font-size: 12px; font-weight: 600;
    border-radius: 6px; padding: 6px 11px;
    border: 1px solid var(--border); background: var(--surface); color: var(--text);
    cursor: pointer; display: inline-flex; align-items: center; gap: 5px;
  }
  button:hover, .file-btn:hover { background: var(--surface-alt); border-color: #cbd5e1; }
  button.primary { background: var(--navy); color: #fff; border-color: var(--navy); }
  button.primary:hover { background: #162d4a; }
  button.active { background: #eff6ff; color: var(--accent); border-color: #93c5fd; }
  .badge {
    font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--surface-alt); color: var(--navy);
  }
  .badge.pass { background: #dcfce7; border-color: #86efac; color: var(--green); }
  .badge.warn { background: #fef3c7; border-color: #fcd34d; color: var(--amber); }

  .brief-bar {
    max-width: 1500px; margin: 12px auto 0; padding: 0 18px;
  }
  .brief-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 14px; display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 10px;
  }
  .brief-card .brief-text { color: var(--text); font-weight: 500; }
  .brief-card .drop-hint {
    font-size: 11.5px; color: var(--muted);
    border: 1px dashed #cbd5e1; border-radius: 6px; padding: 4px 10px; background: var(--surface-alt);
  }
  .brief-card.dragover { border-color: var(--accent); background: #eff6ff; }

  .workspace {
    max-width: 1500px; margin: 12px auto; padding: 0 18px 20px;
    display: grid; grid-template-columns: 330px minmax(520px, 1fr) 340px; gap: 14px;
    align-items: start;
  }
  @media (max-width: 1220px) { .workspace { grid-template-columns: 1fr; } }

  .panel {
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    overflow: hidden;
  }
  .panel-hdr {
    padding: 9px 13px; background: var(--surface-alt); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--navy);
  }
  .panel-body { padding: 12px 13px; }

  .popup-card {
    border: 1px solid var(--border); border-left: 3.5px solid var(--navy);
    border-radius: 6px; padding: 9px 11px; margin-bottom: 9px; background: var(--surface);
  }
  .popup-card.viewer { border-left-color: var(--accent); }
  .popup-card.decision { border-left-color: var(--teal); }
  .popup-card.optics { border-left-color: var(--amber); }
  .popup-label {
    font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--muted); margin-bottom: 3px;
  }
  .popup-title { font-size: 13.5px; font-weight: 700; color: var(--text); margin-bottom: 4px; }
  .popup-text { font-size: 12.5px; color: #334155; }

  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }
  .kv {
    background: var(--surface-alt); border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 8px;
  }
  .kv .k { font-size: 10.5px; color: var(--muted); text-transform: uppercase; }
  .kv .v { font-family: var(--mono); font-size: 12px; font-weight: 700; color: var(--text); }

  .viewport-wrap {
    position: relative; background: #0b111c; border-radius: 6px; overflow: hidden;
    border: 1px solid #cbd5e1; aspect-ratio: 4 / 3;
  }
  #semCanvas { width: 100%; height: 100%; display: block; image-rendering: auto; }
  .hud-pill {
    position: absolute; bottom: 8px; left: 8px; right: 8px;
    display: flex; justify-content: space-between; pointer-events: none;
    font-family: var(--mono); font-size: 11px; color: #e2e8f0;
  }
  .hud-pill span {
    background: rgba(15, 23, 42, 0.78); padding: 3px 8px; border-radius: 4px;
    border: 1px solid rgba(148, 163, 184, 0.3);
  }
  .engine-status {
    position: absolute; top: 8px; left: 8px;
    background: rgba(15, 23, 42, 0.82); color: #f8fafc;
    font-family: var(--mono); font-size: 11px; padding: 3px 8px; border-radius: 4px;
  }

  .scrubber-row {
    display: flex; align-items: center; gap: 8px; margin-top: 10px;
  }
  input[type="range"] { flex: 1; accent-color: var(--navy); cursor: pointer; }
  .speed-group { display: flex; gap: 4px; margin-top: 8px; flex-wrap: wrap; align-items: center; }

  #stageSvg { width: 100%; height: 225px; display: block; background: var(--surface-alt); border: 1px solid var(--border); border-radius: 6px; }
  pre.api-box {
    margin: 0; padding: 9px; background: #0f172a; color: #e2e8f0;
    border-radius: 6px; font-family: var(--mono); font-size: 11px;
    max-height: 230px; overflow: auto; white-space: pre-wrap; word-break: break-word;
  }

  .modal-backdrop {
    position: fixed; inset: 0; background: rgba(15, 23, 42, 0.52);
    display: none; align-items: center; justify-content: center; z-index: 100; padding: 20px;
  }
  .modal-backdrop.open { display: flex; }
  .modal {
    background: var(--surface); border-radius: 10px; border: 1px solid var(--border);
    width: min(960px, 96vw); max-height: 90vh; overflow: auto; box-shadow: 0 20px 50px rgba(0,0,0,0.2);
  }
  .modal-hdr {
    padding: 12px 16px; border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
  }
  .modal-hdr h2 { margin: 0; font-size: 15px; color: var(--navy); }
  #semFrame { position: fixed; left: -9999px; top: 0; width: 1024px; height: 768px; opacity: 0; pointer-events: none; border: 0; }
</style>
</head>
<body>

<div class="topbar">
  <div class="brand">
    <div class="brand-mark">BS</div>
    <div>
      <h1>Bearoscopes · WebGL SEM Execution Telemetry Viewer</h1>
      <div class="sub">Driven by <code>standalone_sem.html</code> Three.js/WebGL physics engine + real agent <code>trace.jsonl</code></div>
    </div>
  </div>
  <div class="toolbar">
    <a href="index.html" class="file-btn" style="text-decoration:none;">Project Hub</a>
    <select id="runSelect"></select>
    <label class="file-btn" title="Select telemetry.json and/or trace.jsonl">
      Load Run Files
      <input id="fileInput" type="file" multiple accept=".json,.jsonl" style="display:none">
    </label>
    <button id="btnGraph">Execution Flow Graph</button>
    <span class="badge pass" id="scoreBadge">LOADING</span>
  </div>
</div>

<div class="brief-bar">
  <div class="brief-card" id="dropZone">
    <div>
      <span class="badge" id="specimenBadge">SPECIMEN</span>
      <span class="brief-text" id="taskBrief" style="margin-left:8px;"></span>
    </div>
    <div class="drop-hint">Tip: Drag &amp; drop any <code>telemetry.json</code> + <code>trace.jsonl</code> here to replay your run</div>
  </div>
</div>

<div class="workspace">
  <!-- LEFT: Operator & Decision Popups -->
  <div class="panel">
    <div class="panel-hdr">
      <span>Viewer &amp; Agent Rationale</span>
      <span id="phaseTag" class="badge">INIT</span>
    </div>
    <div class="panel-body">
      <div class="popup-card viewer">
        <div class="popup-label">What the Viewer Sees (WebGL Physics)</div>
        <div class="popup-title" id="stepTitle">—</div>
        <div class="popup-text" id="viewerNote">—</div>
      </div>

      <div class="popup-card decision">
        <div class="popup-label">Agent Decision &amp; Code Component</div>
        <div class="popup-text" id="decisionNote">—</div>
        <div class="popup-text" id="componentNote" style="margin-top:5px; font-family:var(--mono); font-size:11px; color:#0f766e;">—</div>
      </div>

      <div class="popup-card optics">
        <div class="popup-label">Live Engine Optical State</div>
        <div class="kv-grid">
          <div class="kv"><div class="k">Stage X / Y</div><div class="v" id="kvStage">—</div></div>
          <div class="kv"><div class="k">Mag / HFW</div><div class="v" id="kvMag">—</div></div>
          <div class="kv"><div class="k">Focus / WD</div><div class="v" id="kvFocus">—</div></div>
          <div class="kv"><div class="k">Stig (X, Y)</div><div class="v" id="kvStig">—</div></div>
          <div class="kv"><div class="k">Rot / Tilt</div><div class="v" id="kvGeom">—</div></div>
          <div class="kv"><div class="k">Gun Trans / Det</div><div class="v" id="kvGun">—</div></div>
          <div class="kv"><div class="k">Landing / Probe</div><div class="v" id="kvBeam">—</div></div>
          <div class="kv"><div class="k">Tenengrad / Clip</div><div class="v" id="kvSharp">—</div></div>
          <div class="kv"><div class="k">Charging / Alarm</div><div class="v" id="kvSafety">—</div></div>
          <div class="kv"><div class="k">VLM / Conf</div><div class="v" id="kvVlm">—</div></div>
        </div>
      </div>
    </div>
  </div>

  <!-- CENTER: Exact WebGL Detector Viewport -->
  <div class="panel">
    <div class="panel-hdr">
      <span>Virtual SEM Detector Viewport (1024×768 WebGL)</span>
      <span id="stepCounter" style="font-family:var(--mono);">0 / 0</span>
    </div>
    <div class="panel-body">
      <div class="viewport-wrap">
        <canvas id="semCanvas" width="1024" height="768"></canvas>
        <div class="engine-status" id="engineStatus">Initializing Three.js WebGL Engine…</div>
        <div class="hud-pill">
          <span id="hudLeft">MAG —</span>
          <span id="hudRight">SIM t = 0.00s · ACTION 0</span>
        </div>
      </div>

      <div class="scrubber-row">
        <button class="primary" id="btnPlay">▶ Play</button>
        <button id="btnPrev">◀</button>
        <button id="btnNext">▶</button>
        <input type="range" id="scrubber" min="0" max="0" value="0">
      </div>

      <div class="speed-group">
        <span style="font-size:11.5px; color:var(--muted); font-weight:600;">Playback:</span>
        <button class="spd" data-ms="500">0.5×</button>
        <button class="spd active" data-ms="220">1×</button>
        <button class="spd" data-ms="90">2.5×</button>
        <button class="spd" data-ms="25">Turbo</button>
        <button id="btnCompact" class="active" title="Merge back-to-back set+acquire into single steps (still applies every set to WebGL)">Skip Stationary Pauses: ON</button>
      </div>
      <div class="speed-group">
        <span style="font-size:11.5px; color:var(--muted); font-weight:600;">Window Filter:</span>
        <button class="flt active" data-flt="raw">Raw WebGL</button>
        <button class="flt" data-flt="contrast">Auto-Contrast</button>
        <button class="flt" data-flt="heatmap">Patch Saliency (32×24)</button>
        <button class="flt" data-flt="edges">Tenengrad Edges</button>
        <button id="btnBbox" class="active">Output Box: ON</button>
        <button id="btnRecenter" title="Snap back to agent's recorded stage & mag">Recenter</button>
        <button id="btnAutoRecenter" class="active" title="Automatically recenter when Play is pressed">Auto-Recenter: ON</button>
      </div>
    </div>
  </div>

  <!-- RIGHT: Stage Trajectory + Exact Telemetry Payload -->
  <div class="panel">
    <div class="panel-hdr">
      <span>Stage Trajectory &amp; Telemetry</span>
      <span id="runMeta" style="font-family:var(--mono);">—</span>
    </div>
    <div class="panel-body">
      <svg id="stageSvg" viewBox="0 0 320 240"></svg>
      <div style="margin:9px 0 4px; font-size:11px; font-weight:700; text-transform:uppercase; color:var(--muted);">
        Live Tenengrad Sharpness Curve
      </div>
      <svg id="sharpSvg" viewBox="0 0 320 64" style="width:100%; height:64px; display:block; background:var(--surface-alt); border:1px solid var(--border); border-radius:6px;"></svg>
      <div id="diagSummary" style="margin:8px 0 0; padding:7px 9px; background:var(--surface-alt); border:1px solid var(--border); border-radius:6px; font-family:var(--mono); font-size:11px; color:var(--text);">—</div>
      <div style="margin:9px 0 5px; font-size:11px; font-weight:700; text-transform:uppercase; color:var(--muted);">
        Recorded Telemetry Event (<code>trace.jsonl</code>)
      </div>
      <pre class="api-box" id="apiBox" style="max-height:165px;">{}</pre>
    </div>
  </div>
</div>

<!-- Execution Flow Graph Modal -->
<div class="modal-backdrop" id="graphModal">
  <div class="modal">
    <div class="modal-hdr">
      <h2>UniversalSEMAgent Execution Flow Graph</h2>
      <button id="btnCloseGraph">Close</button>
    </div>
    <div style="padding:14px;">
      <svg id="flowSvg" viewBox="0 0 900 390" style="width:100%; height:auto; background:#f8fafc; border:1px solid #dce2ea; border-radius:8px;"></svg>
    </div>
  </div>
</div>

<iframe id="semFrame" src="standalone_sem.html?engine"></iframe>

<script>
const DEFAULT_RUNS = __DEFAULT_RUNS_JSON__;

let runs = [...DEFAULT_RUNS];
let runIdx = 0;
let steps = [];
let stepIdx = 0;
let compactMode = true;
let playing = false;
let stepMs = 220;
let playTimer = null;
let engineReady = false;
let busy = false;
let showBbox = true;
let autoRecenter = true;
let userExplored = false;
let activeFilter = "raw";
let lastReadouts = null;
let actualDefect = null;
let agentSnapshot = null;
let sharpHistory = [];
let msgSeq = 1;
const pending = new Map();

const semFrame = document.getElementById("semFrame");
const canvas = document.getElementById("semCanvas");
const ctx = canvas.getContext("2d");
const rawCanvas = document.createElement("canvas");
rawCanvas.width = 1024; rawCanvas.height = 768;
const rawCtx = rawCanvas.getContext("2d");
const frameRGBA = rawCtx.createImageData(1024, 768);
const frameU32 = new Uint32Array(frameRGBA.data.buffer);
frameU32.fill(0xFF1C110B);
const ovCanvas = document.createElement("canvas");
ovCanvas.width = 32; ovCanvas.height = 24;
const ovCtx = ovCanvas.getContext("2d");
const edgeCanvas = document.createElement("canvas");
edgeCanvas.width = 512; edgeCanvas.height = 384;
const edgeCtx = edgeCanvas.getContext("2d");

window.addEventListener("message", (ev) => {
  const d = ev.data;
  if (!d || d.__semBridgeReply !== true) return;
  const p = pending.get(d.id);
  if (!p) return;
  pending.delete(d.id);
  if (d.ok) p.resolve(d.res);
  else p.reject(new Error(d.err || "Bridge error"));
});

function callEngine(cmd, payload = {}, timeoutMs = 15000) {
  return new Promise((resolve, reject) => {
    const id = msgSeq++;
    const timer = setTimeout(() => {
      if (pending.has(id)) {
        pending.delete(id);
        reject(new Error("Engine timeout: " + cmd));
      }
    }, timeoutMs);
    pending.set(id, {
      resolve: (v) => { clearTimeout(timer); resolve(v); },
      reject: (e) => { clearTimeout(timer); reject(e); }
    });
    semFrame.contentWindow.postMessage({ __semBridge: true, id, cmd, ...payload }, "*");
  });
}

async function waitForEngine() {
  const statusEl = document.getElementById("engineStatus");
  if (location.protocol === "file:") {
    statusEl.textContent = "Cannot load ES module WebGL over file:// — run: python3 -m http.server 8765 -d docs";
    statusEl.style.background = "rgba(185, 28, 28, 0.92)";
    return;
  }
  for (let i = 0; i < 120; i++) {
    try {
      const res = await callEngine("ping", {}, 250);
      if (res && res.ready) {
        engineReady = true;
        statusEl.textContent = "WebGL Engine Ready (" + res.mode + ")";
        setTimeout(() => { statusEl.style.opacity = "0.75"; }, 800);
        return;
      }
    } catch (_) {}
    await new Promise(r => setTimeout(r, 150));
  }
  statusEl.textContent = "Failed to initialize standalone_sem.html?engine (check console / HTTP server)";
}

function buildSteps(rawTrace) {
  // Collapse consecutive set+acquire when compactMode is ON, while preserving all requested controls to apply!
  const out = [];
  for (let i = 0; i < rawTrace.length; i++) {
    const ev = rawTrace[i];
    if (compactMode && ev.op === "set" && i + 1 < rawTrace.length && rawTrace[i + 1].op === "acquire") {
      const acq = rawTrace[i + 1];
      out.push({
        op: "set+acquire",
        action: ev.action,
        frame: acq.frame,
        sim_t: acq.sim_t,
        wall_s: acq.wall_s,
        requested: ev.requested || {},
        applied: ev.applied || {},
        stage: acq.stage || null,
        mag: acq.mag,
        raw: [ev, acq]
      });
      i++;
    } else {
      out.push({
        op: ev.op,
        name: ev.name ?? null,
        action: ev.action ?? null,
        frame: ev.frame ?? null,
        sim_t: ev.sim_t ?? null,
        wall_s: ev.wall_s ?? null,
        requested: ev.requested || null,
        applied: ev.applied || null,
        stage: ev.stage || null,
        mag: ev.mag ?? null,
        answer: ev.answer ?? null,
        reply: ev.reply ?? null,
        raw: ev
      });
    }
  }
  return out;
}

function describeStep(s, tel) {
  const req = s.requested || {};
  const keys = Object.keys(req);
  if (s.op === "submit") {
    const ansDesc = typeof s.answer?.value === "number"
      ? `Measured value submitted: ${(s.answer.value * 1e6).toFixed(2)} µm.`
      : `Final coordinates submitted: (${((s.answer?.x ?? 0) * 1e6).toFixed(2)} µm, ${((s.answer?.y ?? 0) * 1e6).toFixed(2)} µm).`;
    return {
      phase: "submit",
      title: "Verified Submission",
      viewer: ansDesc,
      decision: `Scored ${tel.submission?.score ?? "—"} in ${tel.actions_used ?? "?"} actions (${tel.wall_elapsed_s?.toFixed(2) ?? "?"}s wall).`,
      comp: "SEMEnvWrapper.submit() -> runs/ telemetry.json"
    };
  }
  if (keys.includes("rot") || keys.includes("srot") || keys.includes("tilt")) {
    return {
      phase: "set",
      title: "Batched Kinematic Baseline Reset",
      viewer: `Resets rotation (${req.rot ?? 0}°), tilt (${req.tilt ?? 0}°), stage home, and baseline detector settings in 1 call.`,
      decision: "Zeros coordinate distortion up front so pixel offsets map linearly to stage µm.",
      comp: "MicroscopeAligner.align() -> POST /controls"
    };
  }
  if (keys.some(k => ["gtX","gtY","gsX","gsY","apX","apY","scX","scY"].includes(k))) {
    return {
      phase: "column",
      title: "Column Beam & Aperture Alignment",
      viewer: `Adjusting ${keys.join(", ")} to center electron beam & eliminate aperture/stig wobble.`,
      decision: "Uses live readouts/quadratics to maximize gun transmission before imaging.",
      comp: "alignment.py :: column_align()"
    };
  }
  if (keys.includes("focus") || keys.includes("stigX") || keys.includes("stigY")) {
    const fmm = req.focus !== undefined ? (req.focus * 1e3).toFixed(3) + " mm" : "—";
    return {
      phase: "focus",
      title: (s.mag || 0) > 1500 ? "High-Mag Fine Focus / Stig" : "Coarse Focus & Stig Sweep",
      viewer: `Sweeping lens focus (${fmm}) and stigmation; WebGL PSF blur updates live with lens settings.`,
      decision: "Bracketing sharpness (Tenengrad / FFT) to lock surface focus.",
      comp: "alignment.py :: autofocus_parabolic()"
    };
  }
  if (keys.includes("brightness") || keys.includes("contrast")) {
    return {
      phase: "focus",
      title: "Detector Brightness & Contrast",
      viewer: `Setting brightness=${req.brightness?.toFixed(1)}, contrast=${req.contrast?.toFixed(1)} to prevent clipping.`,
      decision: "Normalizes histogram dynamic range for downstream ViT/CV detectors.",
      comp: "alignment.py :: calibrate_contrast_brightness()"
    };
  }
  if (keys.includes("stageX") || keys.includes("stageY")) {
    const sx = typeof req.stageX === "number" ? (req.stageX * 1e6).toFixed(1) + " µm" : "—";
    const sy = typeof req.stageY === "number" ? (req.stageY * 1e6).toFixed(1) + " µm" : "—";
    const highMag = (req.mag || s.mag || 0) > 900;
    return {
      phase: highMag ? "zoom" : "scan",
      title: highMag ? "Target Slew & High-Mag Verification" : "Stage Tile Search Sweep",
      viewer: `Slewing stage to (${sx}, ${sy}) at ${req.mag || s.mag || "—"}× magnification.`,
      decision: highMag ? "Centering candidate defect for high-SNR verification." : "Scanning specimen tiles to localize anomaly.",
      comp: highMag ? "navigation.pixel_to_stage_delta()" : "navigation.spiral_tiles() + AnomalyDINO"
    };
  }
  if (keys.includes("mag") || keys.includes("res") || keys.includes("dwell")) {
    return {
      phase: (req.mag || 0) > 1500 ? "hq" : "zoom",
      title: `Mag / Scan Mode (${req.mag || s.mag || "—"}×, ${req.res || "current"})`,
      viewer: `Configuring magnification=${req.mag ?? "—"}×, resolution=${req.res ?? "—"}, dwell=${req.dwell ?? "—"}s.`,
      decision: "Balancing scan speed during search vs. high-SNR 1024×768 verification.",
      comp: "SEMEnvWrapper.acquire_fast() / acquire_hq()"
    };
  }
  return {
    phase: "scan",
    title: s.op === "acquire" ? `Acquire Frame #${s.frame}` : `Control Update (Action #${s.action})`,
    viewer: `Scanning frame at ${s.mag ?? "—"}× magnification.`,
    decision: "Collecting detector scanlines for perception pipeline.",
    comp: "SEMEnvWrapper.acquire()"
  };
}

function renderLinesToCanvas(linesObj) {
  if (!linesObj || !linesObj.chunks) return;
  for (const ch of linesObj.chunks) {
    const bin = atob(ch.pixels);
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const u16 = new Uint16Array(u8.buffer);
    const step = ch.step || 1;
    const rows = ch.rows, width = ch.width, r0 = ch.row0, c0 = ch.col0;
    const sw = Math.floor(width / step);
    const sh = Math.floor(rows / step);
    for (let sy = 0; sy < sh; sy++) {
      const valRow = sy * sw;
      for (let sx = 0; sx < sw; sx++) {
        const g = u16[valRow + sx] >> 8;
        const rgba = (255 << 24) | (g << 16) | (g << 8) | g;
        for (let dy = 0; dy < step; dy++) {
          const y = r0 + sy * step + dy;
          if (y >= 768) continue;
          const base = y * 1024 + c0 + sx * step;
          for (let dx = 0; dx < step; dx++) {
            frameU32[base + dx] = rgba;
          }
        }
      }
    }
  }
  rawCtx.putImageData(frameRGBA, 0, 0);
}

function infernoColor(t) {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.33) {
    const u = c / 0.33;
    return [Math.round(12 + 120 * u), Math.round(8 + 20 * u), Math.round(30 + 110 * u)];
  }
  if (c < 0.66) {
    const u = (c - 0.33) / 0.33;
    return [Math.round(132 + 108 * u), Math.round(28 + 80 * u), Math.round(140 - 105 * u)];
  }
  const u = (c - 0.66) / 0.34;
  return [Math.round(240 + 15 * u), Math.round(108 + 140 * u), Math.round(35 + 115 * u)];
}

function compositeViewport() {
  ctx.clearRect(0, 0, 1024, 768);
  ctx.drawImage(rawCanvas, 0, 0);

  const px = frameRGBA.data;
  if (activeFilter === "contrast") {
    const hist = new Uint32Array(256);
    for (let i = 0; i < px.length; i += 16) hist[px[i]]++;
    const tot = px.length / 16;
    let acc = 0, p2 = 0, p98 = 255;
    for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= tot * 0.02) { p2 = v; break; } }
    acc = 0;
    for (let v = 255; v >= 0; v--) { acc += hist[v]; if (acc >= tot * 0.02) { p98 = v; break; } }
    const span = Math.max(4, p98 - p2);
    const outImg = ctx.createImageData(1024, 768);
    const dst = outImg.data;
    for (let i = 0; i < px.length; i += 4) {
      const g = Math.max(0, Math.min(255, Math.round(((px[i] - p2) * 255) / span)));
      dst[i] = g; dst[i + 1] = g; dst[i + 2] = g; dst[i + 3] = 255;
    }
    ctx.putImageData(outImg, 0, 0);
  } else if (activeFilter === "heatmap") {
    // 32x24 patch attention / saliency score (local variance + gradient energy z-scored vs median patch)
    const scores = new Float32Array(32 * 24);
    for (let py = 0; py < 24; py++) {
      for (let px0 = 0; px0 < 32; px0++) {
        let sum = 0, sum2 = 0, grad = 0, n = 0;
        const y0 = py * 32, x0 = px0 * 32;
        for (let y = y0; y < y0 + 32; y += 2) {
          for (let x = x0; x < x0 + 32; x += 2) {
            const idx = (y * 1024 + x) * 4;
            const v = px[idx];
            const vx = px[idx + 8] ?? v;
            const vy = px[((y + 2 < 768 ? y + 2 : y) * 1024 + x) * 4];
            sum += v; sum2 += v * v;
            grad += Math.abs(vx - v) + Math.abs(vy - v);
            n++;
          }
        }
        const mean = sum / n;
        const varv = Math.max(0, sum2 / n - mean * mean);
        scores[py * 32 + px0] = Math.sqrt(varv) + 0.65 * (grad / n);
      }
    }
    const sorted = Array.from(scores).sort((a, b) => a - b);
    const med = sorted[Math.floor(sorted.length * 0.5)] || 1;
    const p95 = Math.max(med + 4, sorted[Math.floor(sorted.length * 0.96)] || med + 20);
    const img = ovCtx.createImageData(32, 24);
    for (let i = 0; i < 32 * 24; i++) {
      const norm = Math.max(0, Math.min(1, (scores[i] - med * 0.85) / (p95 - med * 0.85)));
      const [r, g, b] = infernoColor(norm);
      img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = Math.round(35 + 175 * Math.pow(norm, 1.3));
    }
    ovCtx.putImageData(img, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(ovCanvas, 0, 0, 1024, 768);
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.lineWidth = 1;
    for (let x = 32; x < 1024; x += 32) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 768); ctx.stroke(); }
    for (let y = 32; y < 768; y += 32) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(1024, y); ctx.stroke(); }
    ctx.restore();
  } else if (activeFilter === "edges") {
    const eimg = edgeCtx.createImageData(512, 384);
    for (let y = 1; y < 383; y++) {
      const ry = y * 2;
      for (let x = 1; x < 511; x++) {
        const rx = x * 2;
        const l = px[(ry * 1024 + (rx - 2)) * 4];
        const r = px[(ry * 1024 + (rx + 2)) * 4];
        const u = px[((ry - 2) * 1024 + rx) * 4];
        const d = px[((ry + 2) * 1024 + rx) * 4];
        const mag = Math.min(255, Math.round(Math.hypot(r - l, d - u) * 1.4));
        const o = (y * 512 + x) * 4;
        eimg.data[o] = 20; eimg.data[o + 1] = mag; eimg.data[o + 2] = Math.min(255, Math.round(mag * 1.15));
        eimg.data[o + 3] = Math.min(220, mag + 20);
      }
    }
    edgeCtx.putImageData(eimg, 0, 0);
    ctx.save();
    ctx.globalCompositeOperation = "screen";
    ctx.drawImage(edgeCanvas, 0, 0, 1024, 768);
    ctx.restore();
  }

  // Output Bounding Box & projected target coordinate overlay
  if (showBbox && runs.length > 0 && lastReadouts) {
    const tel = runs[runIdx].telemetry || {};
    const diag = tel.det_diagnostics || {};
    const sub = tel.submission || {};
    const ans = tel.answer || {};
    const ro = lastReadouts;
    const isFinal = stepIdx >= steps.length - 2;

    function stageToPixel(tx_m, ty_m) {
      const dx_m = ro.stage.x - tx_m;
      const dy_m = ro.stage.y - ty_m;
      const rad = (ro.stage.rot * Math.PI) / 180;
      const cosR = Math.cos(rad), sinR = Math.sin(rad);
      const tiltC = Math.max(0.35, Math.cos((ro.stage.tilt * Math.PI) / 180));
      const rx_m = dx_m * cosR + dy_m * sinR;
      const ry_m = (-dx_m * sinR + dy_m * cosR) * tiltC;
      return { u: 512 + rx_m / ro.pixel, v: 384 + ry_m / ro.pixel };
    }

    // 1) Project answer {x, y} from stage meters into current frame pixels
    if (typeof ans.x === "number" && typeof ans.y === "number" && ro.pixel > 0) {
      const { u, v } = stageToPixel(ans.x, ans.y);
      if (u >= -120 && u <= 1144 && v >= -120 && v <= 888) {
        ctx.save();
        ctx.strokeStyle = isFinal ? "#22c55e" : "#38bdf8";
        ctx.lineWidth = 2.5;
        ctx.beginPath(); ctx.arc(u, v, 18, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(u - 26, v); ctx.lineTo(u + 26, v); ctx.moveTo(u, v - 26); ctx.lineTo(u, v + 26); ctx.stroke();

        // 2) Draw detector bounding box scaled physically by (finalPixel / ro.pixel) so zooming out shrinks it cleanly
        let finalPixel = ro.pixel;
        for (let k = steps.length - 1; k >= 0; k--) {
          if (typeof steps[k].raw?.pixel === "number") { finalPixel = steps[k].raw.pixel; break; }
          if (Array.isArray(steps[k].raw) && typeof steps[k].raw[1]?.pixel === "number") { finalPixel = steps[k].raw[1].pixel; break; }
        }
        const scaleRatio = finalPixel / ro.pixel;
        let bw = null, bh = null;
        if (Array.isArray(diag.bbox) && diag.bbox.length === 4) {
          bw = (diag.bbox[2] - diag.bbox[0]) * scaleRatio;
          bh = (diag.bbox[3] - diag.bbox[1]) * scaleRatio;
        } else if (typeof diag.rw === "number" && typeof diag.rh === "number") {
          bw = diag.rw * scaleRatio;
          bh = diag.rh * scaleRatio;
        } else {
          const boxUm = typeof diag.eq_d_um === "number" ? Math.max(2.0, diag.eq_d_um * 3.0) : 6.0;
          const sz = (boxUm * 1e-6) / ro.pixel;
          bw = sz; bh = sz;
        }
        bw = Math.max(8, Math.min(700, bw));
        bh = Math.max(8, Math.min(700, bh));
        const bx = u - bw / 2, by = v - bh / 2;
        ctx.setLineDash(isFinal ? [] : [7, 5]);
        ctx.fillStyle = isFinal ? "rgba(34, 197, 94, 0.12)" : "rgba(56, 189, 248, 0.10)";
        ctx.fillRect(bx, by, bw, bh);
        ctx.strokeRect(bx, by, bw, bh);
        ctx.setLineDash([]);

        const lbl = isFinal
          ? `Agent Answer (${sub.correct ? "PASS" : "DONE"} · ${sub.score ?? "—"})`
          : `Agent Answer (${(ans.x * 1e6).toFixed(1)}, ${(ans.y * 1e6).toFixed(1)} µm)`;
        ctx.font = "700 13px sans-serif";
        const tw = ctx.measureText(lbl).width + 14;
        const ly = Math.max(24, by - 6);
        ctx.fillStyle = isFinal ? "rgba(21, 128, 61, 0.92)" : "rgba(15, 23, 42, 0.86)";
        ctx.fillRect(bx, ly - 18, tw, 22);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(lbl, bx + 7, ly - 3);
        ctx.restore();
      }
    } else if (isFinal && typeof diag.rw === "number" && typeof diag.rh === "number") {
      // Measurement tasks (e.g., patch-unetched) without {x, y} answer
      const bw = diag.rw, bh = diag.rh, bx = 512 - bw / 2, by = 384 - bh / 2;
      ctx.save();
      ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 2.5;
      ctx.fillStyle = "rgba(34, 197, 94, 0.10)";
      ctx.fillRect(bx, by, bw, bh); ctx.strokeRect(bx, by, bw, bh);
      const valUm = typeof ans.value === "number" ? (ans.value * 1e6).toFixed(2) + " µm" : "—";
      const lbl = `MEASURED ${valUm} · Score ${sub.score ?? "—"}`;
      ctx.font = "700 13px sans-serif";
      ctx.fillStyle = "rgba(21, 128, 61, 0.92)";
      ctx.fillRect(bx, Math.max(24, by - 24), ctx.measureText(lbl).width + 14, 22);
      ctx.fillStyle = "#fff";
      ctx.fillText(lbl, bx + 7, Math.max(24, by - 24) + 15);
      ctx.restore();
    }

    // 3) Actual Defect marker from WebGL semApi.metrics() for side-by-side comparison
    if (actualDefect && ro.pixel > 0) {
      const { u: au, v: av } = stageToPixel(actualDefect.x_m, actualDefect.y_m);
      if (au >= -120 && au <= 1144 && av >= -120 && av <= 888) {
        ctx.save();
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2.4;
        ctx.beginPath();
        ctx.moveTo(au, av - 16); ctx.lineTo(au + 16, av);
        ctx.lineTo(au, av + 16); ctx.lineTo(au - 16, av); ctx.closePath();
        ctx.stroke();
        const tag = actualDefect.seeded ? "Actual Defect" : "Actual (Local Seed)";
        const albl = `${tag} (${(actualDefect.x_m * 1e6).toFixed(1)}, ${(actualDefect.y_m * 1e6).toFixed(1)} µm)`;
        ctx.font = "700 12px sans-serif";
        const atw = ctx.measureText(albl).width + 12;
        ctx.fillStyle = "rgba(180, 83, 9, 0.90)";
        ctx.fillRect(au + 18, av - 11, atw, 20);
        ctx.fillStyle = "#fff";
        ctx.fillText(albl, au + 24, av + 3);
        ctx.restore();
      }
    }
  }
}

function inferFlaws(tel) {
  if (Array.isArray(tel.flaws)) return tel.flaws;
  const s = ((tel.challenge_id || "") + " " + (tel.task_kind || "")).toLowerCase();
  if (s.includes("patch-etched") || s.includes("patch_etched")) return ["patch_etched"];
  if (s.includes("patch-unetched") || s.includes("patch_unetched")) return ["patch_unetched"];
  if (s.includes("track-short") || s.includes("track_short")) return ["track_short"];
  if (s.includes("track-crack") || s.includes("track_crack")) return ["track_crack"];
  if (s.includes("gap-particle") || s.includes("gap_particle")) return ["gap_particle"];
  if (s.includes("pad-crack") || s.includes("pad_crack")) return ["pad_crack"];
  if (s.includes("cone")) return ["cone"];
  if (s.includes("particle")) return ["particle"];
  return [];
}

function buildConfigurePayload(tel, trace) {
  if (tel.configure && typeof tel.configure === "object") {
    const cfg = JSON.parse(JSON.stringify(tel.configure));
    if (!Array.isArray(cfg.defects) || cfg.defects.length === 0) {
      const flaws = Array.isArray(cfg.flaws) && cfg.flaws.length > 0 ? cfg.flaws : inferFlaws(tel);
      if (flaws.length > 0) {
        const anchor = flaws[0] === "cone" ? "lens" : flaws[0];
        cfg.defects = [{ id: "actual_defect", anchor, at: [0, 0, 0], size: 2.0, skip: [], prims: [] }];
      }
    }
    return cfg;
  }
  const cfg = { specimen: tel.specimen || "soimems" };
  if (typeof tel.seed32 === "number") cfg.seed32 = tel.seed32;
  else if (typeof tel.seed === "number") cfg.seed32 = tel.seed >>> 0;
  const flaws = inferFlaws(tel);
  if (flaws.length > 0) {
    cfg.flaws = flaws;
    const anchor = flaws[0] === "cone" ? "lens" : flaws[0];
    cfg.defects = [{ id: "actual_defect", anchor, at: [0, 0, 0], size: 2.0, skip: [], prims: [] }];
  }
  if (tel.opts && typeof tel.opts === "object") cfg.opts = tel.opts;
  if (typeof tel.dust === "number") cfg.dust = tel.dust;

  // Recover hidden column misalignments (G0, GS0, A0, SC0) from the agent's calibrated set values
  // and working distance (wd) from the first acquire so playback doesn't misalign a pre-aligned column into static.
  let gtX = 0, gtY = 0, gsX = 0, gsY = 0, apX = 0, apY = 0, scX = 0, scY = 0;
  let hasCol = false, firstWd = null;
  for (const ev of (trace || [])) {
    if (ev.op === "set" && ev.requested) {
      const r = ev.requested;
      if (typeof r.gtX === "number") { gtX = r.gtX; hasCol = true; }
      if (typeof r.gtY === "number") { gtY = r.gtY; hasCol = true; }
      if (typeof r.gsX === "number") { gsX = r.gsX; hasCol = true; }
      if (typeof r.gsY === "number") { gsY = r.gsY; hasCol = true; }
      if (typeof r.apX === "number") { apX = r.apX; hasCol = true; }
      if (typeof r.apY === "number") { apY = r.apY; hasCol = true; }
      if (typeof r.scX === "number") { scX = r.scX; hasCol = true; }
      if (typeof r.scY === "number") { scY = r.scY; hasCol = true; }
    }
    if (ev.op === "acquire") {
      if (firstWd === null && ev.stage && typeof ev.stage.wd === "number") firstWd = ev.stage.wd;
      break;
    }
  }
  if (hasCol) {
    const clamp1 = v => Math.max(-1, Math.min(1, v));
    cfg.hidden = {
      gunAligned: false,
      G0: [clamp1(-gtX), clamp1(-gtY)],
      GS0: [clamp1(-gsX), clamp1(-gsY)],
      A0: [clamp1(-apX), clamp1(-apY)],
      SC0: [clamp1(-scX), clamp1(-scY)]
    };
  }
  if (typeof firstWd === "number") {
    cfg.start = { controls: { wd: firstWd } };
  }
  return cfg;
}

async function initRun(idx) {
  stopPlay();
  if (runs.length === 0) {
    document.getElementById("specimenBadge").textContent = "NO RUN LOADED";
    document.getElementById("taskBrief").textContent = "Load or drag-and-drop telemetry.json + trace.jsonl from a real run to replay.";
    document.getElementById("scoreBadge").textContent = "READY";
    document.getElementById("scoreBadge").className = "badge";
    drawFlowGraph("set");
    return;
  }
  runIdx = idx;
  const run = runs[runIdx];
  const tel = run.telemetry;
  steps = buildSteps(run.trace);
  stepIdx = 0;
  sharpHistory = new Array(steps.length).fill(null);

  document.getElementById("specimenBadge").textContent = `${(tel.specimen || "SEM").toUpperCase()} · ${tel.challenge_id || run.name}`;
  document.getElementById("taskBrief").textContent = tel.brief || "Recorded execution telemetry";
  const sub = tel.submission || {};
  const sb = document.getElementById("scoreBadge");
  sb.textContent = `${sub.correct ? "PASS" : "RUN"} · Score ${sub.score ?? "—"} · ${tel.actions_used ?? "?"} acts`;
  sb.className = "badge " + (sub.correct ? "pass" : "warn");
  document.getElementById("runMeta").textContent = `${tel.frames_acquired ?? "?"} frames · ${(tel.wall_elapsed_s ?? 0).toFixed(2)}s`;
  document.getElementById("scrubber").max = Math.max(0, steps.length - 1);

  if (engineReady) {
    frameU32.fill(0xFF1C110B);
    ctx.putImageData(frameRGBA, 0, 0);
    const cfgRes = await callEngine("batch", { configure: buildConfigurePayload(tel, run.trace), stream: true, metrics: true });
    actualDefect = null;
    const hasSeed = (typeof tel.seed32 === "number" || typeof tel.seed === "number");
    if (cfgRes && cfgRes.metrics && Array.isArray(cfgRes.metrics.defects) && cfgRes.metrics.defects.length > 0) {
      const at = cfgRes.metrics.defects[0].at;
      if (Array.isArray(at) && at.length === 3) {
        actualDefect = { x_m: -at[0] * 1e-6, y_m: -at[2] * 1e-6, seeded: hasSeed };
      }
    }
    userExplored = false;
    await applyUpTo(0);
  }
}

async function applyUpTo(targetIdx) {
  if (!engineReady || busy || steps.length === 0) return;
  busy = true;
  try {
    // If jumping backwards or user manually panned/zoomed while paused, restore exact recorded state
    const startFrom = (targetIdx < stepIdx || userExplored) ? 0 : stepIdx;
    if (targetIdx < stepIdx || userExplored) {
      await callEngine("batch", { configure: buildConfigurePayload(runs[runIdx].telemetry, runs[runIdx].trace), stream: true });
    }
    let lastOut = null;
    for (let i = startFrom; i <= targetIdx; i++) {
      const s = steps[i];
      const isTarget = (i === targetIdx);
      if (!isTarget) {
        const mid = {};
        if (s.requested && Object.keys(s.requested).length > 0) mid.set = s.requested;
        if (s.op === "act" && s.name) mid.act = s.name;
        if (Object.keys(mid).length > 0) await callEngine("batch", mid);
      } else {
        const pre = await callEngine("batch", {
          ...(s.requested && Object.keys(s.requested).length > 0 ? { set: s.requested } : {}),
          ...(s.op === "act" && s.name ? { act: s.name } : {}),
          stream: false,
          readouts: true
        });
        const ft = Math.min(Math.max((pre.readouts?.frameTime || 0.4) + 0.05, 0.2), 10.0);
        lastOut = await callEngine("batch", {
          stream: true,
          step: ft,
          lines: true,
          readouts: true,
          get: ["focus", "stigX", "stigY", "rot", "tilt", "mag", "stageX", "stageY"]
        });
      }
    }
    stepIdx = targetIdx;
    userExplored = false;
    if (lastOut && lastOut.readouts) {
      lastReadouts = lastOut.readouts;
      agentSnapshot = { stageX: lastReadouts.stage.x, stageY: lastReadouts.stage.y, mag: lastReadouts.mag };
    }
    if (lastOut && lastOut.lines) renderLinesToCanvas(lastOut.lines);
    compositeViewport();
    updatePanels(lastOut ? lastOut.readouts : null, lastOut ? lastOut.get : null);
  } finally {
    busy = false;
  }
}

function updatePanels(ro, ctrl) {
  const run = runs[runIdx];
  const tel = run.telemetry;
  const s = steps[stepIdx];
  const info = describeStep(s, tel);

  document.getElementById("stepCounter").textContent = `${stepIdx + 1} / ${steps.length}`;
  document.getElementById("scrubber").value = stepIdx;
  document.getElementById("phaseTag").textContent = info.phase.toUpperCase();
  document.getElementById("stepTitle").textContent = info.title;
  document.getElementById("viewerNote").textContent = info.viewer;
  document.getElementById("decisionNote").textContent = info.decision;
  document.getElementById("componentNote").textContent = info.comp;
  document.getElementById("apiBox").textContent = JSON.stringify(s.raw, null, 2);

    if (ro) {
    const sx = (ro.stage.x * 1e6).toFixed(2), sy = (ro.stage.y * 1e6).toFixed(2);
    const wd = (ro.stage.wd * 1e3).toFixed(2);
    const foc = (ro.focus * 1e3).toFixed(3);
    const hfw = (ro.hfw * 1e6).toFixed(1);
    document.getElementById("kvStage").textContent = `${sx}, ${sy} µm`;
    document.getElementById("kvMag").textContent = `${ro.mag.toFixed(0)}× / ${hfw} µm`;
    document.getElementById("kvFocus").textContent = `${foc} / ${wd} mm`;
    document.getElementById("kvStig").textContent = ctrl ? `${ctrl.stigX.toFixed(3)}, ${ctrl.stigY.toFixed(3)}` : "—";
    document.getElementById("kvGeom").textContent = `${ro.stage.rot.toFixed(1)}° / ${ro.stage.tilt.toFixed(1)}°`;
    document.getElementById("kvGun").textContent = `${(ro.gunTransmission * 100).toFixed(0)}% · ${ro.detector}`;
    const landKv = typeof ro.landing === "number" ? (ro.landing / 1e3).toFixed(1) : "—";
    const curPa = typeof ro.probeCurrent === "number" ? (ro.probeCurrent * 1e12).toFixed(0) : "—";
    document.getElementById("kvBeam").textContent = `${landKv} kV / ${curPa} pA`;
    document.getElementById("kvSafety").textContent = `${ro.charging ? "CHG!" : "OK"} / ${ro.touchAlarm ? "ALARM!" : "0"}`;
    const confStr = typeof tel.confidence === "number" ? tel.confidence.toFixed(2) : "—";
    document.getElementById("kvVlm").textContent = `${tel.llm_calls ?? 0} calls · ${confStr}`;

    // Compute live Tenengrad sharpness & clipping % on frameRGBA
    const px = frameRGBA.data;
    let gradSum = 0, clipCnt = 0, nSamp = 0;
    for (let y = 2; y < 766; y += 4) {
      for (let x = 2; x < 1022; x += 4) {
        const i = (y * 1024 + x) * 4;
        const v = px[i];
        if (v <= 2 || v >= 253) clipCnt++;
        const gx = px[i + 8] - px[i - 8];
        const gy = px[((y + 2) * 1024 + x) * 4] - px[((y - 2) * 1024 + x) * 4];
        gradSum += gx * gx + gy * gy;
        nSamp++;
      }
    }
    const tenengrad = Math.round(gradSum / Math.max(1, nSamp));
    const clipPct = ((clipCnt * 100) / Math.max(1, nSamp)).toFixed(1);
    sharpHistory[stepIdx] = tenengrad;
    document.getElementById("kvSharp").textContent = `${tenengrad} / ${clipPct}%`;
    drawSharpnessCurve();

    const tb = tel.timing_breakdown || {};
    const al = tel.alignment || {};
    const diag = tel.det_diagnostics || {};
    const agentMode = (tel.llm_calls || 0) > 0
      ? `UniversalSEMAgent (CV + DINOv2 + VLM×${tel.llm_calls})`
      : `UniversalSEMAgent (CV/AnomalyDINO · VLM skipped)`;
    const diagParts = Object.entries(diag).slice(0, 4).map(([k, v]) => `${k}=${typeof v === "number" ? v.toFixed(2) : v}`);
    document.getElementById("diagSummary").textContent =
      `${agentMode} | Align ${al.actions ?? "?"} acts (gunT=${((al.gun_transmission ?? 0)*100).toFixed(0)}%) | ` +
      `HTTP ${tb.http_calls ?? "?"} · Compute ${tb.client_compute_s ?? "?"}s · Wait ${tb.wait_wall_s ?? "?"}s` +
      (diagParts.length ? ` | ${diagParts.join(" · ")}` : "");

    document.getElementById("hudLeft").textContent = `MAG ${ro.mag.toFixed(0)}× · HFW ${hfw} µm · ROT ${ro.stage.rot.toFixed(1)}° · TILT ${ro.stage.tilt.toFixed(1)}°`;
    document.getElementById("hudRight").textContent = `SIM t = ${(s.sim_t ?? ro.t).toFixed(2)}s · ACT ${s.action ?? "—"}`;
    drawStageMap(ro, tel);
  }
  drawFlowGraph(info.phase);
}

function drawSharpnessCurve() {
  const svg = document.getElementById("sharpSvg");
  const vals = sharpHistory.map((v, i) => (v === null ? null : { i, v })).filter(Boolean);
  if (vals.length === 0) { svg.innerHTML = ""; return; }
  const maxV = Math.max(10, ...vals.map(p => p.v));
  const n = Math.max(1, sharpHistory.length - 1);
  const pts = vals.map(p => `${(10 + (p.i / n) * 300).toFixed(1)},${(56 - (p.v / maxV) * 46).toFixed(1)}`).join(" ");
  const cur = sharpHistory[stepIdx];
  const cx = (10 + (stepIdx / n) * 300).toFixed(1);
  const cy = cur !== null ? (56 - (cur / maxV) * 46).toFixed(1) : "56";
  svg.innerHTML = `<polyline points="${pts}" fill="none" stroke="#0f766e" stroke-width="1.8"/>` +
    `<circle cx="${cx}" cy="${cy}" r="3.5" fill="#2563eb"/>` +
    `<text x="10" y="12" fill="#475569" font-size="9" font-family="monospace">Peak Tenengrad: ${maxV}</text>`;
}

function drawStageMap(ro, tel) {
  const svg = document.getElementById("stageSvg");
  const mapX = um => 160 + (um / 420) * 130;
  const mapY = um => 120 - (um / 420) * 100;
  let out = `<rect x="22" y="14" width="276" height="212" rx="6" fill="#fff" stroke="#cbd5e1" stroke-width="1.3"/>`;
  out += `<line x1="160" y1="14" x2="160" y2="226" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
  out += `<line x1="22" y1="120" x2="298" y2="120" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;

  if (actualDefect) {
    const ax = mapX(actualDefect.x_m * 1e6), ay = mapY(actualDefect.y_m * 1e6);
    out += `<polygon points="${ax},${ay-6} ${ax+6},${ay} ${ax},${ay+6} ${ax-6},${ay}" fill="rgba(245,158,11,0.2)" stroke="#d97706" stroke-width="1.6"/>`;
    out += `<text x="${ax + 8}" y="${ay + 3}" fill="#b45309" font-size="9.5" font-weight="700">Actual</text>`;
  }
  if (tel.answer && typeof tel.answer.x === "number") {
    const tx = mapX(tel.answer.x * 1e6), ty = mapY(tel.answer.y * 1e6);
    out += `<circle cx="${tx}" cy="${ty}" r="6" fill="rgba(220,38,38,0.12)" stroke="#dc2626" stroke-width="1.6"/>`;
    out += `<text x="${tx + 8}" y="${ty + 3}" fill="#b91c1c" font-size="9.5" font-weight="700">Target</text>`;
  }

  const pts = [];
  for (let i = 0; i <= stepIdx; i++) {
    const st = steps[i].stage;
    const rq = steps[i].requested;
    if (st) pts.push(`${mapX(st.x * 1e6).toFixed(1)},${mapY(st.y * 1e6).toFixed(1)}`);
    else if (rq && rq.stageX !== undefined && rq.stageY !== undefined) pts.push(`${mapX(rq.stageX * 1e6).toFixed(1)},${mapY(rq.stageY * 1e6).toFixed(1)}`);
  }
  if (pts.length > 1) out += `<polyline points="${pts.join(" ")}" fill="none" stroke="#2563eb" stroke-width="1.8" stroke-opacity="0.8"/>`;

  const cx = mapX(ro.stage.x * 1e6), cy = mapY(ro.stage.y * 1e6);
  const fw = Math.max(7, Math.min(120, ((ro.hfw * 1e6) / 420) * 130));
  const fh = fw * 0.75 * Math.max(0.45, Math.cos(ro.stage.tilt * Math.PI / 180));
  out += `<g transform="translate(${cx.toFixed(1)},${cy.toFixed(1)}) rotate(${(-ro.stage.rot).toFixed(1)})">`;
  out += `<rect x="${(-fw/2).toFixed(1)}" y="${(-fh/2).toFixed(1)}" width="${fw.toFixed(1)}" height="${fh.toFixed(1)}" fill="rgba(15,118,110,0.15)" stroke="#0f766e" stroke-width="1.6"/></g>`;
  svg.innerHTML = out;
}

function drawFlowGraph(activeRole) {
  const svg = document.getElementById("flowSvg");
  const nodes = [
    { id: "reset", x: 35, y: 40, w: 190, h: 64, t: "Batched Baseline", s: "POST /controls (rot/tilt/home)", roles: ["set"] },
    { id: "col", x: 265, y: 40, w: 190, h: 64, t: "Column Alignment", s: "gt / ap / sc Quadratic", roles: ["column"] },
    { id: "focus", x: 495, y: 40, w: 190, h: 64, t: "Focus & Stigmation", s: "Tenengrad / FFT Sweep", roles: ["focus"] },
    { id: "scan", x: 65, y: 165, w: 220, h: 68, t: "Zone Search & ViT", s: "spiral_tiles + AnomalyDINO", roles: ["scan"] },
    { id: "slew", x: 340, y: 165, w: 220, h: 68, t: "Pixel → Stage Slew", s: "pixel_to_stage_delta", roles: ["zoom"] },
    { id: "hq", x: 615, y: 165, w: 220, h: 68, t: "1024×768 HQ Verify", s: "micro_autofocus + verify", roles: ["hq"] },
    { id: "sub", x: 335, y: 290, w: 230, h: 68, t: "Submit & Telemetry", s: "POST /submit · runs/ trace", roles: ["submit"] },
  ];
  const edges = [["reset","col"],["col","focus"],["focus","scan"],["scan","slew"],["slew","hq"],["hq","sub"]];
  const byId = Object.fromEntries(nodes.map(n => [n.id, n]));
  let out = `<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L0,6 L7,3 z" fill="#64748b"/></marker></defs>`;
  edges.forEach(([a,b]) => {
    const na = byId[a], nb = byId[b];
    const x1 = na.x + na.w, y1 = na.y + na.h/2, x2 = nb.x, y2 = nb.y + nb.h/2;
    if (y1 === y2) out += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#94a3b8" stroke-width="1.8" marker-end="url(#arr)"/>`;
    else out += `<path d="M ${na.x+na.w/2} ${na.y+na.h} L ${na.x+na.w/2} ${y1+32} L ${nb.x+nb.w/2} ${y1+32} L ${nb.x+nb.w/2} ${nb.y}" fill="none" stroke="#94a3b8" stroke-width="1.8" marker-end="url(#arr)"/>`;
  });
  nodes.forEach(n => {
    const active = n.roles.includes(activeRole);
    out += `<rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="8" fill="${active ? "#1e3a5f" : "#fff"}" stroke="${active ? "#1e3a5f" : "#cbd5e1"}" stroke-width="${active ? 2.2 : 1.3}"/>`;
    out += `<text x="${n.x+n.w/2}" y="${n.y+27}" text-anchor="middle" fill="${active ? "#fff" : "#0f172a"}" font-size="12.5" font-weight="700">${n.t}</text>`;
    out += `<text x="${n.x+n.w/2}" y="${n.y+46}" text-anchor="middle" fill="${active ? "#cbd5e1" : "#64748b"}" font-size="10.5">${n.s}</text>`;
  });
  svg.innerHTML = out;
}

function stopPlay() {
  playing = false;
  if (playTimer) { clearTimeout(playTimer); playTimer = null; }
  document.getElementById("btnPlay").textContent = "▶ Play";
  canvas.style.cursor = "grab";
}

async function recenterToAgent() {
  if (!engineReady || !agentSnapshot || busy) return;
  busy = true;
  try {
    await callEngine("batch", { set: agentSnapshot, stream: false });
    const pre = await callEngine("batch", { readouts: true });
    const ft = Math.min(Math.max((pre.readouts?.frameTime || 0.4) + 0.05, 0.2), 10.0);
    const out = await callEngine("batch", {
      stream: true, step: ft, lines: true, readouts: true,
      get: ["focus", "stigX", "stigY", "rot", "tilt", "mag", "stageX", "stageY"]
    });
    userExplored = false;
    if (out.readouts) lastReadouts = out.readouts;
    if (out.lines) renderLinesToCanvas(out.lines);
    compositeViewport();
    updatePanels(out.readouts || null, out.get || null);
  } finally {
    busy = false;
  }
}

async function manualExploreSet(patch) {
  if (!engineReady || playing || busy) return;
  busy = true;
  userExplored = true;
  try {
    const pre = await callEngine("batch", { set: patch, stream: false, readouts: true });
    const ft = Math.min(Math.max((pre.readouts?.frameTime || 0.3) + 0.04, 0.16), 3.0);
    const out = await callEngine("batch", {
      stream: true, step: ft, lines: true, readouts: true,
      get: ["focus", "stigX", "stigY", "rot", "tilt", "mag", "stageX", "stageY"]
    });
    if (out.readouts) lastReadouts = out.readouts;
    if (out.lines) renderLinesToCanvas(out.lines);
    compositeViewport();
    updatePanels(out.readouts || null, out.get || null);
  } finally {
    busy = false;
  }
}

async function tickPlay() {
  if (!playing) return;
  if (stepIdx < steps.length - 1) {
    await applyUpTo(stepIdx + 1);
    if (playing) playTimer = setTimeout(tickPlay, stepMs);
  } else {
    stopPlay();
  }
}

document.getElementById("btnPlay").onclick = async () => {
  if (playing) return stopPlay();
  if (stepIdx >= steps.length - 1) stepIdx = 0;
  if (autoRecenter && userExplored) await recenterToAgent();
  playing = true;
  canvas.style.cursor = "default";
  document.getElementById("btnPlay").textContent = "⏸ Pause";
  tickPlay();
};
document.getElementById("btnPrev").onclick = () => { stopPlay(); if (stepIdx > 0) applyUpTo(stepIdx - 1); };
document.getElementById("btnNext").onclick = () => { stopPlay(); if (stepIdx < steps.length - 1) applyUpTo(stepIdx + 1); };
document.getElementById("scrubber").oninput = (e) => { stopPlay(); applyUpTo(Number(e.target.value)); };

document.querySelectorAll(".spd").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".spd").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    stepMs = Number(btn.dataset.ms);
  };
});

document.querySelectorAll(".flt").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".flt").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.flt;
    compositeViewport();
  };
});

document.getElementById("btnBbox").onclick = () => {
  showBbox = !showBbox;
  const b = document.getElementById("btnBbox");
  b.classList.toggle("active", showBbox);
  b.textContent = `Output Box: ${showBbox ? "ON" : "OFF"}`;
  compositeViewport();
};

document.getElementById("btnRecenter").onclick = () => {
  if (!playing) recenterToAgent();
};

document.getElementById("btnAutoRecenter").onclick = () => {
  autoRecenter = !autoRecenter;
  const b = document.getElementById("btnAutoRecenter");
  b.classList.toggle("active", autoRecenter);
  b.textContent = `Auto-Recenter: ${autoRecenter ? "ON" : "OFF"}`;
};

let dragState = null;
let dragTarget = null;
let dragLoopRunning = false;

function screenDeltaToStage(dxPx, dyPx, ro) {
  const rad = (ro.stage.rot * Math.PI) / 180;
  const cosR = Math.cos(rad), sinR = Math.sin(rad);
  const tiltC = Math.max(0.35, Math.cos((ro.stage.tilt * Math.PI) / 180));
  const rx_m = dxPx * ro.pixel;
  const ry_m = (dyPx * ro.pixel) / tiltC;
  return {
    dx_m: rx_m * cosR - ry_m * sinR,
    dy_m: rx_m * sinR + ry_m * cosR
  };
}

async function pumpDragLoop() {
  if (dragLoopRunning || !engineReady) return;
  dragLoopRunning = true;
  try {
    while (dragTarget) {
      const target = dragTarget;
      dragTarget = null;
      userExplored = true;
      const out = await callEngine("batch", {
        set: { stageX: target.stageX, stageY: target.stageY, fastMove: true, res: "256x192", dwell: 2e-7 },
        stream: true, step: 0.04, lines: true, readouts: true,
        get: ["focus", "stigX", "stigY", "rot", "tilt", "mag", "stageX", "stageY"]
      });
      if (out.readouts) lastReadouts = out.readouts;
      if (out.lines) renderLinesToCanvas(out.lines);
      compositeViewport();
      updatePanels(out.readouts || null, out.get || null);
    }
  } finally {
    dragLoopRunning = false;
  }
}

canvas.style.cursor = "grab";
canvas.addEventListener("pointerdown", (e) => {
  if (playing || !lastReadouts) return;
  dragState = {
    x: e.clientX,
    y: e.clientY,
    stageX: lastReadouts.stage.x,
    stageY: lastReadouts.stage.y,
    moved: false
  };
  canvas.style.cursor = "grabbing";
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener("pointermove", (e) => {
  if (!dragState || playing || !lastReadouts) return;
  const rect = canvas.getBoundingClientRect();
  const dxPx = ((e.clientX - dragState.x) * 1024) / Math.max(1, rect.width);
  const dyPx = ((e.clientY - dragState.y) * 768) / Math.max(1, rect.height);
  dragState.x = e.clientX;
  dragState.y = e.clientY;
  if (Math.hypot(dxPx, dyPx) < 0.5) return;
  dragState.moved = true;
  const { dx_m, dy_m } = screenDeltaToStage(dxPx, dyPx, lastReadouts);
  const clampM = v => Math.max(-6e-4, Math.min(6e-4, v));
  dragState.stageX = clampM(dragState.stageX + dx_m);
  dragState.stageY = clampM(dragState.stageY + dy_m);
  dragTarget = { stageX: dragState.stageX, stageY: dragState.stageY };
  pumpDragLoop();
});
canvas.addEventListener("pointerup", async (e) => {
  if (!dragState || playing) { dragState = null; return; }
  const wasMoved = dragState.moved;
  const finalPos = { stageX: dragState.stageX, stageY: dragState.stageY };
  dragState = null;
  canvas.style.cursor = "grab";
  if (wasMoved) {
    dragTarget = null;
    while (dragLoopRunning) await new Promise(r => setTimeout(r, 20));
    await manualExploreSet({ stageX: finalPos.stageX, stageY: finalPos.stageY, fastMove: false, res: "1024x768", dwell: 6e-7 });
  }
});
canvas.addEventListener("wheel", (e) => {
  if (playing || !lastReadouts) return;
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.25 : 0.8;
  const newMag = Math.max(20, Math.min(100000, lastReadouts.mag * factor));
  manualExploreSet({ mag: newMag });
}, { passive: false });

document.getElementById("btnCompact").onclick = async () => {
  stopPlay();
  compactMode = !compactMode;
  const b = document.getElementById("btnCompact");
  b.classList.toggle("active", compactMode);
  b.textContent = `Skip Stationary Pauses: ${compactMode ? "ON" : "OFF"}`;
  await initRun(runIdx);
};

function populateRunSelect() {
  const sel = document.getElementById("runSelect");
  sel.innerHTML = "";
  runs.forEach((r, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = `${r.name} (${r.telemetry.actions_used ?? "?"} acts, score ${r.telemetry.submission?.score ?? "—"})`;
    sel.appendChild(opt);
  });
  sel.value = runIdx;
}
document.getElementById("runSelect").onchange = (e) => initRun(Number(e.target.value));

async function handleUploadedFiles(fileList) {
  let tel = null, trace = null, name = "custom-run";
  try {
    for (const f of fileList) {
      const txt = await f.text();
      if (f.name.endsWith(".json")) {
        tel = JSON.parse(txt);
        name = tel.challenge_id || f.name.replace(/\.json$/, "");
      } else if (f.name.endsWith(".jsonl")) {
        trace = txt.split(/\r?\n/).filter(l => l.trim()).map(l => JSON.parse(l));
      }
    }
  } catch (err) {
    alert("Failed to parse telemetry file: " + (err && err.message ? err.message : err));
    return;
  }
  if (!trace) { alert("Please include a trace.jsonl file."); return; }
  runs.unshift({ name, telemetry: tel || { challenge_id: name, specimen: "soimems", brief: "Uploaded trace.jsonl" }, trace });
  populateRunSelect();
  await initRun(0);
}

document.getElementById("fileInput").onchange = (e) => handleUploadedFiles(e.target.files);
const dz = document.getElementById("dropZone");
dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
dz.ondragleave = () => dz.classList.remove("dragover");
dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("dragover"); handleUploadedFiles(e.dataTransfer.files); };

const modal = document.getElementById("graphModal");
document.getElementById("btnGraph").onclick = () => modal.classList.add("open");
document.getElementById("btnCloseGraph").onclick = () => modal.classList.remove("open");
modal.onclick = (e) => { if (e.target === modal) modal.classList.remove("open"); };

(async () => {
  populateRunSelect();
  await waitForEngine();
  await initRun(0);
})();
</script>
</body>
</html>
"""


def build(run_dirs: list[Path] | None = None) -> None:
    sem_path = _extract_standalone_sem()
    runs = _load_default_runs(run_dirs or [])
    safe_json = json.dumps(runs, separators=(",", ":")).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__DEFAULT_RUNS_JSON__", safe_json)
    out = DOCS / "viewer.html"
    out.write_text(html, encoding="utf-8")
    print(f"Wrote {sem_path} ({sem_path.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB) with {len(runs)} runs")


if __name__ == "__main__":
    import sys
    build([Path(p) for p in sys.argv[1:]])
