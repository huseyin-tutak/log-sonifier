"""Zero-dependency HTTP + SSE browser audio bridge and live Web Audio oscilloscope."""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from log_sonifier.rules import SoundEvent

_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>log-sonifier — Live Browser Audio Bridge</title>
<style>
  :root { color-scheme: dark; }
  body {
    margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    background: #0b1018; color: #e2e8f0; padding: 20px;
  }
  .wrap { max-width: 960px; margin: 0 auto; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between;
    align-items: center; gap: 10px;
  }
  .title-row { display: flex; align-items: center; gap: 10px; }
  h1 { font-size: 18px; margin: 0; color: #38bdf8; }
  .badge {
    font-size: 11px; padding: 3px 8px; border-radius: 999px;
    background: #1e293b; color: #facc15; border: 1px solid #334155;
  }
  .badge.ok { background: #052e16; color: #4ade80; border-color: #166534; }
  .badge.err { background: #450a0a; color: #f87171; border-color: #991b1b; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  button {
    background: #0284c7; color: #fff; border: 0; border-radius: 6px;
    padding: 7px 12px; font: inherit; font-size: 12px; cursor: pointer; font-weight: 600;
  }
  button.secondary { background: #1e293b; color: #cbd5e1; border: 1px solid #334155; }
  button.active { background: #16a34a; color: #fff; border-color: #16a34a; }
  .vol-wrap {
    display: flex; align-items: center; gap: 6px; font-size: 12px; color: #94a3b8;
    background: #111827; border: 1px solid #1f2937; border-radius: 6px; padding: 5px 10px;
  }
  input[type=range] { width: 90px; accent-color: #38bdf8; }
  .stats {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 10px; margin: 16px 0;
  }
  .card {
    background: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 10px 12px;
  }
  .label { font-size: 11px; color: #94a3b8; text-transform: uppercase; }
  .val { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .err { color: #f87171; } .warn { color: #facc15; } .anom { color: #c084fc; }
  canvas {
    width: 100%; height: 190px; background: #060a10; border: 1px solid #1f2937;
    border-radius: 8px; display: block;
  }
  .vis-grid {
    display: grid; grid-template-columns: 2fr 1fr; gap: 10px;
  }
  @media (max-width: 720px) { .vis-grid { grid-template-columns: 1fr; } }
  #mixer {
    display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px;
  }
  .ch {
    background: #111827; border: 1px solid #1f2937; border-radius: 6px;
    padding: 6px 8px; display: flex; align-items: center; gap: 6px; font-size: 11px;
  }
  .ch button { padding: 2px 6px; font-size: 10px; }
  .ch button.m-on { background: #dc2626; }
  .ch button.s-on { background: #ca8a04; color: #020617; }
  #feed {
    margin-top: 12px; height: 210px; overflow-y: auto; background: #060a10;
    border: 1px solid #1f2937; border-radius: 8px; padding: 10px; font-size: 12px;
  }
  .row { padding: 2px 0; border-bottom: 1px solid #0f172a; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-row">
      <h1>log-sonifier // live audio bridge</h1>
      <span id="connBadge" class="badge">Connecting...</span>
    </div>
    <div class="controls">
      <button id="audioBtn">Enable Browser Audio</button>
      <button id="droneBtn" class="secondary">Drone: Off</button>
      <button id="viewBtn" class="secondary">View: Scope</button>
      <button id="testBtn" class="secondary">Test Tone</button>
      <label class="vol-wrap">Vol <input id="volSlider" type="range" min="0" max="150" value="60" />
        <span id="volVal">60%</span>
      </label>
    </div>
  </header>
  <div class="stats">
    <div class="card"><div class="label">Events</div><div class="val" id="sEvents">0</div></div>
    <div class="card">
      <div class="label">Warnings</div><div class="val warn" id="sWarns">0</div>
    </div>
    <div class="card"><div class="label">Errors</div><div class="val err" id="sErrors">0</div></div>
    <div class="card">
      <div class="label">Anomalies</div><div class="val anom" id="sAnom">0</div>
    </div>
    <div class="card"><div class="label">Last Pitch</div><div class="val" id="sPitch">—</div></div>
  </div>
  <div class="vis-grid">
    <canvas id="scope" width="600" height="190"></canvas>
    <canvas id="radar" width="300" height="190"></canvas>
  </div>
  <div id="mixer"></div>
  <div id="feed"></div>
</div>
<script>
let ctx = null, analyser = null, masterGain = null, enabled = false;
let droneOn = false, droneNodes = null, viewMode = "scope";
const counts = { events: 0, warns: 0, errors: 0, anom: 0 };
const services = new Map();
const mutedSvcs = new Set();
const soloSvcs = new Set();
const btn = document.getElementById("audioBtn");
const droneBtn = document.getElementById("droneBtn");
const viewBtn = document.getElementById("viewBtn");
const testBtn = document.getElementById("testBtn");
const volSlider = document.getElementById("volSlider");
const volVal = document.getElementById("volVal");
const connBadge = document.getElementById("connBadge");
const mixerEl = document.getElementById("mixer");
const feed = document.getElementById("feed");
const canvas = document.getElementById("scope");
const g = canvas.getContext("2d");
const radar = document.getElementById("radar");
const rg = radar.getContext("2d");

function shouldPlayService(svc) {
  const name = svc || "default";
  if (soloSvcs.size > 0) return soloSvcs.has(name);
  return !mutedSvcs.has(name);
}

function renderMixer() {
  mixerEl.innerHTML = "";
  services.forEach((info, name) => {
    const ch = document.createElement("div");
    ch.className = "ch";
    const lbl = document.createElement("span");
    lbl.textContent = `${name} (${info.count})`;
    const mBtn = document.createElement("button");
    mBtn.textContent = "M";
    mBtn.className = mutedSvcs.has(name) ? "m-on" : "secondary";
    mBtn.onclick = () => {
      if (mutedSvcs.has(name)) mutedSvcs.delete(name); else mutedSvcs.add(name);
      renderMixer();
    };
    const sBtn = document.createElement("button");
    sBtn.textContent = "S";
    sBtn.className = soloSvcs.has(name) ? "s-on" : "secondary";
    sBtn.onclick = () => {
      if (soloSvcs.has(name)) soloSvcs.delete(name); else soloSvcs.add(name);
      renderMixer();
    };
    ch.append(lbl, mBtn, sBtn);
    mixerEl.append(ch);
  });
}

function recordServiceHit(ev) {
  const name = ev.service || "default";
  const prev = services.get(name) || { count: 0, pan: 0, pitch: 440, kind: "normal", hitAt: 0 };
  prev.count++;
  prev.pan = ev.pan || 0;
  prev.pitch = ev.pitch_hz || 440;
  prev.kind = ev.kind || "normal";
  prev.hitAt = performance.now();
  const isNew = !services.has(name);
  services.set(name, prev);
  if (isNew || prev.count % 5 === 0) renderMixer();
}

function drawRadar() {
  rg.fillStyle = "#060a10"; rg.fillRect(0, 0, radar.width, radar.height);
  rg.strokeStyle = "#1e293b"; rg.lineWidth = 1;
  rg.beginPath();
  rg.moveTo(radar.width / 2, 10); rg.lineTo(radar.width / 2, radar.height - 10);
  rg.moveTo(10, radar.height / 2); rg.lineTo(radar.width - 10, radar.height / 2);
  rg.stroke();
  rg.fillStyle = "#64748b"; rg.font = "10px monospace";
  rg.fillText("L", 8, 16); rg.fillText("STEREO RADAR", radar.width / 2 - 38, 16);
  rg.fillText("R", radar.width - 16, 16);
  const now = performance.now();
  services.forEach((info, name) => {
    const x = ((info.pan + 1) * 0.5) * (radar.width - 40) + 20;
    const normP = Math.min(1, Math.max(0, (Math.log2(info.pitch / 110)) / 3.5));
    const y = (1 - normP) * (radar.height - 44) + 24;
    const age = Math.min(1, (now - info.hitAt) / 900);
    const col = info.kind === "error" || info.kind === "incident" ? "#f87171"
      : (info.kind === "warn" ? "#facc15"
      : (info.kind === "anomaly" || info.kind === "novelty" ? "#c084fc" : "#38bdf8"));
    if (age < 1) {
      rg.strokeStyle = col; rg.globalAlpha = 1 - age;
      rg.beginPath(); rg.arc(x, y, 6 + age * 18, 0, Math.PI * 2); rg.stroke();
      rg.globalAlpha = 1;
    }
    rg.fillStyle = shouldPlayService(name) ? col : "#475569";
    rg.beginPath(); rg.arc(x, y, 4.5, 0, Math.PI * 2); rg.fill();
    rg.fillStyle = "#cbd5e1"; rg.fillText(name.slice(0, 12), x + 7, y + 3);
  });
}

function ensureAudio() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    masterGain = ctx.createGain();
    masterGain.gain.value = Number(volSlider.value) / 100;
    analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    masterGain.connect(analyser);
    analyser.connect(ctx.destination);
  }
  if (ctx.state === "suspended") ctx.resume();
}

function startDrone() {
  if (!ctx || droneNodes) return;
  const freqs = [65.41, 98.0, 164.81, 92.5, 155.56];
  const oscs = [], gains = [];
  const rootGain = ctx.createGain();
  rootGain.gain.value = 0.045;
  rootGain.connect(masterGain);
  freqs.forEach((f, idx) => {
    const o = ctx.createOscillator();
    const gn = ctx.createGain();
    o.type = "sine"; o.frequency.value = f;
    gn.gain.value = idx === 0 ? 0.5 : (idx < 3 ? 0.3 : 0.0);
    o.connect(gn); gn.connect(rootGain); o.start();
    oscs.push(o); gains.push(gn);
  });
  droneNodes = { oscs, gains, rootGain };
}

function stopDrone() {
  if (!droneNodes) return;
  droneNodes.oscs.forEach(o => { try { o.stop(); } catch (_) {} });
  droneNodes.rootGain.disconnect();
  droneNodes = null;
}

function updateDroneTension(errorRate) {
  if (!droneNodes || !ctx) return;
  const t = Math.min(1, Math.max(0, (errorRate || 0) / 0.15));
  const now = ctx.currentTime;
  droneNodes.gains[1].gain.setTargetAtTime(0.45 * (1 - t), now, 0.25);
  droneNodes.gains[2].gain.setTargetAtTime(0.25 * (1 - t), now, 0.25);
  droneNodes.gains[3].gain.setTargetAtTime(0.45 * t, now, 0.25);
  droneNodes.gains[4].gain.setTargetAtTime(0.30 * t, now, 0.25);
}

btn.onclick = () => {
  ensureAudio();
  enabled = !enabled;
  if (!enabled) stopDrone();
  else if (droneOn) startDrone();
  btn.textContent = enabled ? "Audio Active (Mute)" : "Enable Browser Audio";
  btn.classList.toggle("active", enabled);
};

droneBtn.onclick = () => {
  ensureAudio();
  droneOn = !droneOn;
  if (droneOn && enabled) startDrone(); else stopDrone();
  droneBtn.textContent = droneOn ? "Drone: On" : "Drone: Off";
  droneBtn.classList.toggle("active", droneOn);
};

viewBtn.onclick = () => {
  viewMode = viewMode === "scope" ? "spectrum" : "scope";
  viewBtn.textContent = viewMode === "scope" ? "View: Scope" : "View: FFT";
};

volSlider.oninput = () => {
  volVal.textContent = volSlider.value + "%";
  if (masterGain && ctx) {
    masterGain.gain.setTargetAtTime(Number(volSlider.value) / 100, ctx.currentTime, 0.02);
  }
};

testBtn.onclick = () => {
  ensureAudio();
  if (!enabled) {
    enabled = true;
    btn.textContent = "Audio Active (Mute)";
    btn.classList.add("active");
  }
  playEvent({ kind: "test", pitch_hz: 523.25, frequencies_hz: [523.25, 659.25, 783.99],
    arpeggio_step_ms: 45, duration_ms: 180, gain: 0.28, waveform: "sine", pan: 0 });
};

function playEvent(ev) {
  if (!enabled || !ctx) return;
  if (!shouldPlayService(ev.service)) return;
  const freqs = ev.frequencies_hz || [ev.pitch_hz];
  const step = (ev.arpeggio_step_ms || 0) / 1000;
  const dur = Math.max(0.025, (ev.duration_ms || 40) / 1000);
  const panner = ctx.createStereoPanner ? ctx.createStereoPanner() : null;
  if (panner) { panner.pan.value = ev.pan || 0; panner.connect(masterGain); }
  const target = panner || masterGain;
  const base = ctx.currentTime + 0.005;
  freqs.forEach((f, idx) => {
    const osc = ctx.createOscillator();
    const env = ctx.createGain();
    osc.type = ev.waveform === "square"
      ? "square"
      : (ev.waveform === "triangle" ? "triangle" : "sine");
    osc.frequency.value = f;
    const t0 = base + idx * step;
    const peak = Math.min(0.6, (ev.gain || 0.15) / Math.sqrt(freqs.length));
    env.gain.setValueAtTime(0.0001, t0);
    env.gain.linearRampToValueAtTime(peak, t0 + 0.01);
    env.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    osc.connect(env); env.connect(target);
    osc.start(t0); osc.stop(t0 + dur + 0.02);
  });
}

function drawVisual() {
  requestAnimationFrame(drawVisual);
  drawRadar();
  g.fillStyle = "#060a10"; g.fillRect(0, 0, canvas.width, canvas.height);
  if (!analyser) return;
  if (viewMode === "spectrum") {
    const bins = new Uint8Array(analyser.frequencyBinCount);
    analyser.getByteFrequencyData(bins);
    const bars = 64;
    const step = Math.max(1, Math.floor(bins.length / bars));
    const barW = canvas.width / bars;
    for (let i = 0; i < bars; i++) {
      const v = bins[i * step] / 255;
      const h = v * (canvas.height - 10);
      g.fillStyle = v > 0.7 ? "#f87171" : (v > 0.4 ? "#c084fc" : "#38bdf8");
      g.fillRect(i * barW + 1, canvas.height - h, Math.max(2, barW - 2), h);
    }
    return;
  }
  const buf = new Uint8Array(analyser.fftSize);
  analyser.getByteTimeDomainData(buf);
  g.strokeStyle = "#38bdf8"; g.lineWidth = 2; g.beginPath();
  const slice = canvas.width / buf.length;
  for (let i = 0; i < buf.length; i++) {
    const y = (buf[i] / 128.0) * (canvas.height / 2);
    if (i === 0) g.moveTo(0, y); else g.lineTo(i * slice, y);
  }
  g.stroke();
}

const es = new EventSource("/events");
es.onopen = () => {
  connBadge.textContent = "Connected";
  connBadge.className = "badge ok";
};
es.onerror = () => {
  connBadge.textContent = "Reconnecting...";
  connBadge.className = "badge err";
};
es.onmessage = (msg) => {
  const ev = JSON.parse(msg.data);
  counts.events++;
  if (ev.kind === "warn") counts.warns++;
  if (ev.kind === "error" || ev.kind === "incident") counts.errors++;
  if (ev.kind === "anomaly") counts.anom++;
  document.getElementById("sEvents").textContent = counts.events;
  document.getElementById("sWarns").textContent = counts.warns;
  document.getElementById("sErrors").textContent = counts.errors;
  document.getElementById("sAnom").textContent = counts.anom;
  document.getElementById("sPitch").textContent = ev.pitch_hz.toFixed(0) + " Hz";
  if (typeof ev.error_rate === "number") updateDroneTension(ev.error_rate);
  recordServiceHit(ev);
  playEvent(ev);
  const row = document.createElement("div");
  row.className = "row";
  const pan = (ev.pan || 0).toFixed(2);
  const svc = ev.service ? ` (${ev.service})` : "";
  row.textContent = `[${ev.kind}]${svc} ${ev.pitch_hz.toFixed(1)}Hz pan=${pan} ${ev.line || ""}`;
  feed.prepend(row);
  while (feed.children.length > 80) feed.removeChild(feed.lastChild);
};
drawVisual();
</script>
</body>
</html>
"""


def parse_web_spec(spec: str) -> tuple[str, int]:
    """Parse ``PORT`` or ``HOST:PORT`` for ``--web``."""
    stripped = spec.strip()
    if ":" in stripped:
        host, port_str = stripped.rsplit(":", 1)
        host = host or "127.0.0.1"
    else:
        host = "127.0.0.1"
        port_str = stripped
    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"Invalid --web port {port_str!r}") from exc
    if not (0 <= port <= 65535):
        raise ValueError(f"Port must be in [0, 65535], got {port}")
    return host, port


def format_prometheus_metrics(metrics: dict[str, float]) -> str:
    """Format telemetry counters in Prometheus text exposition format (0.0.4)."""
    help_map = {
        "log_sonifier_lines_total": ("Total log lines processed", "counter"),
        "log_sonifier_events_played_total": ("Total sound events synthesized", "counter"),
        "log_sonifier_events_throttled_total": ("Total sound events rate-limited", "counter"),
        "log_sonifier_warnings_total": ("Total warning log lines matched", "counter"),
        "log_sonifier_errors_total": ("Total error log lines matched", "counter"),
        "log_sonifier_incidents_total": ("Total escalated error-storm incidents", "counter"),
        "log_sonifier_anomalies_total": ("Total statistical latency anomalies", "counter"),
        "log_sonifier_novelties_total": ("Total newly discovered log templates", "counter"),
        "log_sonifier_unique_templates": ("Number of unique learned log templates", "gauge"),
        "log_sonifier_last_latency_ms": ("Most recently captured latency metric in ms", "gauge"),
    }
    lines: list[str] = []
    for name, value in metrics.items():
        desc, metric_type = help_map.get(name, (name, "gauge"))
        lines.append(f"# HELP {name} {desc}")
        lines.append(f"# TYPE {name} {metric_type}")
        lines.append(f"{name} {value}")
    return "\n".join(lines) + "\n"


class WebBridgeServer:
    """Lightweight HTTP + SSE + Prometheus ``/metrics`` server for browser audio & telemetry."""

    def __init__(
        self,
        spec: str = "127.0.0.1:8765",
        *,
        metrics_provider: Callable[[], dict[str, float]] | None = None,
    ) -> None:
        self.host, self.requested_port = parse_web_spec(spec)
        self._metrics_provider = metrics_provider
        self._subscribers: list[queue.Queue[str | None]] = []
        self._sub_lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.bound_port: int = self.requested_port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.bound_port}/"

    def publish(
        self,
        event: SoundEvent,
        *,
        line_preview: str = "",
        error_rate: float = 0.0,
    ) -> None:
        """Broadcast a sound event to all connected SSE clients without blocking."""
        payload = json.dumps(
            {
                "kind": event.kind,
                "pitch_hz": event.pitch_hz,
                "frequencies_hz": list(event.frequencies_hz),
                "duration_ms": event.duration_ms,
                "gain": event.gain,
                "waveform": event.waveform,
                "pan": event.pan,
                "arpeggio_step_ms": event.arpeggio_step_ms,
                "metric_value": event.metric_value,
                "service": event.service or "default",
                "error_rate": round(float(error_rate), 4),
                "line": line_preview[:140],
            }
        )
        with self._sub_lock:
            for sub in list(self._subscribers):
                try:
                    sub.put_nowait(payload)
                except queue.Full:
                    pass

    def _register(self) -> queue.Queue[str | None]:
        q: queue.Queue[str | None] = queue.Queue(maxsize=128)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def _unregister(self, q: queue.Queue[str | None]) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def start(self) -> str:
        """Start the background HTTP server and return its URL."""
        if self._server is not None:
            return self.url

        bridge = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/", "/index.html"):
                    body = _DASHBOARD_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/metrics":
                    metrics = (
                        bridge._metrics_provider()
                        if bridge._metrics_provider is not None
                        else {}
                    )
                    body = format_prometheus_metrics(metrics).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    sub = bridge._register()
                    try:
                        while True:
                            try:
                                msg = sub.get(timeout=0.5)
                            except queue.Empty:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                                continue
                            if msg is None:
                                break
                            self.wfile.write(f"data: {msg}\n\n".encode())
                            self.wfile.flush()
                    except OSError:
                        pass
                    finally:
                        bridge._unregister(sub)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

        server = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        server.daemon_threads = True
        self._server = server
        self.bound_port = int(server.server_address[1])
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="log-sonifier-web",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def stop(self) -> None:
        """Close all SSE streams and shut down the HTTP server cleanly."""
        with self._sub_lock:
            for sub in self._subscribers:
                try:
                    sub.put_nowait(None)
                except queue.Full:
                    pass
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
