# `log-sonifier`

[![CI](https://github.com/huseyin-tutak/log-sonifier/actions/workflows/ci.yml/badge.svg)](https://github.com/huseyin-tutak/log-sonifier/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/demo-Try%20in%20Browser-38bdf8.svg)](https://huseyin-tutak.github.io/log-sonifier/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Typed: PEP 561](https://img.shields.io/badge/typing-typed-brightgreen.svg)](src/log_sonifier/py.typed)

Real-time procedural ambient audio monitor for streaming terminal logs, multi-service files, network Syslog sockets, Docker/Kubernetes streams, and remote SSH servers. **[Try the zero-install live Web Audio demo in your browser →](https://huseyin-tutak.github.io/log-sonifier/)**

![log-sonifier live acoustic console and procedural DSP waveforms](docs/assets/demo.svg)

Pipe any long-running build, Docker container, or server log stream into `log-sonifier`—or wrap commands directly with `log-sonifier run -- ...`, tail multiple service files in stereo (`--follow`), listen on UDP/TCP (`--listen`), or stream live audio to your local browser (`--web`). Every line is forwarded verbatim to `stdout` while matched events are synthesized in real time into unobtrusive, stereo ambient audio.

### Why Procedural Synthesis Instead of Audio Files?

- **Zero external media assets:** No `.wav` or `.mp3` files to bundle or license—every soft click, minor warning interval, ascending build arpeggio, error chord, descending incident motif, shimmering anomaly chime, and health-reactive ambient drone is synthesized on the fly with `numpy`.
- **Metric-, JSON-, and anomaly-aware acoustics:** Captures `latency=450ms` / JSON `latency_ms` fields for musical pentatonic pitch mapping, pans services across stereo, ducks normal clicks during critical errors (*sidechain ducking*), and detects unexpected Z-score latency spikes automatically—always soft-limited to `[-1.0, 1.0]`.
- **Non-blocking, O(1) streaming WAV & headless-safe:** Synthesis and stereo mixing run on a background thread (`threading` + `queue` + `sounddevice`) with an LRU waveform cache. Measured throughput exceeds **35,000 lines/sec (~27 µs/line overhead)**.

## Architecture

```mermaid
flowchart LR
    IN["stdin / run / docker / k8s / --follow / --replay / --listen / --otlp"] --> PASS["Pass-Through stdout<br/>(+ optional --highlight)"]
    IN --> COAL["StackTraceCoalescer"]
    COAL --> MATCH["RuleMatcher<br/>(Regex + JSON/logfmt + Metric Pitch)"]
    MATCH --> ANOM["Anomaly & Novelty<br/>(Z-Score Spikes + Auto-Templates)"]
    MATCH --> THROT["EventThrottler<br/>(Token Bucket + Escalation + Recovery)"]
    ANOM --> PLAY["AudioPlayer Worker<br/>(Non-blocking + Kalimba/FM/Marimba DSP)"]
    THROT --> PLAY
    PLAY --> MIX["Stereo Mixer<br/>(Panning + Drone + Ducking + VU)"]
    MIX --> SPK["sounddevice Speakers"]
    MIX --> WAV["Streaming 16-bit WAV"]
    THROT --> WEB["Web Bridge v3<br/>(Stereo Radar + Service Mute/Solo + /metrics)"]
    THROT --> OSC["OSC 1.0 UDP<br/>(Sonic Pi / SuperCollider / DAWs)"]
    THROT --> HOOK["Webhooks / Desktop / Report"]
```

## Installation

Requires Python 3.11+.

```bash
# Quick isolated CLI install with pipx or uv
pipx install git+https://github.com/huseyin-tutak/log-sonifier.git
# or run without installing:
uvx --from git+https://github.com/huseyin-tutak/log-sonifier.git log-sonifier --test-sounds

# Local editable development install
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -e ".[dev]"
# macOS / Linux
.venv/bin/pip install -e ".[dev]"
```

Package manager templates are also included under [`packaging/scoop/`](packaging/scoop/log-sonifier.json) and [`packaging/homebrew/`](packaging/homebrew/log-sonifier.rb).

## Quick Start

```bash
# Instant 1-command interactive showcase (kalimba + ambient drone + full-screen TUI)
log-sonifier demo

# Full-screen interactive TUI acoustic studio (live VU meters, kalimba timbre, filter/pause, hold at end)
log-sonifier --profile pentatonic --timbre kalimba --drone --tui --hold run -- python -u scripts/fake_logs.py

# Direct Docker & Kubernetes one-command shortcuts
log-sonifier --timbre marimba --tui docker my-api-container
log-sonifier --tui k8s pod/checkout-api-0 -n production

# Command-wrapper mode (real-time streaming on Windows/macOS/Linux; preserves exit code)
log-sonifier --profile pentatonic --drone --hud --highlight --keys --summary run -- python -u scripts/fake_logs.py

# Interactive config wizard (creates ./log-sonifier.toml)
log-sonifier init

# Multi-file stereo orchestra (left -> center -> right panning per file)
log-sonifier --follow api.log --follow worker.log --follow db.log --prefix-source --hud

# OpenTelemetry OTLP/HTTP JSON log receiver (POST /v1/logs, gzip supported) + Web Stereo Radar
log-sonifier --otlp 127.0.0.1:4318 --web 127.0.0.1:8765 --novelty --timbre kalimba --tui

# Listen on UDP/TCP Syslog socket
log-sonifier --listen udp:5514 --profile http --hud

# Post-mortem acoustic replay of a historical log at 10x speed
log-sonifier --replay incident.log --speed 10 --profile pentatonic --hud --report postmortem.md

# Remote SSH browser audio bridge + live oscilloscope + Prometheus /metrics
log-sonifier --no-audio --web 127.0.0.1:8765 run -- python -u scripts/fake_logs.py

# Build / test runner monitoring (ascending C-major arpeggio on PASSED)
log-sonifier --profile build --report session.md --summary run -- pytest -v

# Incident/anomaly Slack or Discord webhooks + idle dead-man's switch
log-sonifier --idle-alert 30 --webhook https://hooks.slack.com/services/... --notify --follow app.log

# Validate a custom TOML rule file (ideal for CI)
log-sonifier check log-sonifier.toml

# Explain per-line rule matches, suppressions, and rate-limiting on stderr
log-sonifier --profile k8s --explain --no-audio --follow app.log

# Stream live Open Sound Control (OSC 1.0) UDP packets to Sonic Pi / SuperCollider / TouchDesigner
log-sonifier --profile pentatonic --osc 127.0.0.1:9000 run -- python -u scripts/fake_logs.py

# Audition all sounds of a profile in 2 seconds
log-sonifier --profile pentatonic --test-sounds
```

## Built-in Profiles

| Profile | Description |
| :--- | :--- |
| `ambient` | Soft center sine clicks, right-panned minor third for `WARN`, warm A-minor triad for `ERROR` |
| `minimal` | Ultra-quiet, short cues for long background sessions |
| `pentatonic` | C-major pentatonic quantized ambient tones for zero ear fatigue |
| `build` | Ascending C-major arpeggio on `PASSED`/`BUILT`, warning interval on `SKIPPED`, deep triad on `FAILED` |
| `http` | HTTP status-code aware (`5xx` error, `4xx` warn, `2xx` click with latency pitch) |
| `retro` | 8-bit chiptune square/triangle waves |
| `k8s` | Kubernetes-aware (`OOMKilled`/`CrashLoopBackOff`/`Evicted` error, `Probe failed`/`Unhealthy` warn, `Pod Ready` arpeggio) |
| `database` | Database-aware (`DEADLOCK`/`lock timeout` error, `slow query`/`replication lag` warn, `checkpoint complete` arpeggio) |

## Key CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `run -- <cmd...>` | — | Wrap a command directly, streaming stdout/stderr in real time, preserving exit code, and playing an exit-code fanfare (`--no-exit-chime` to disable) |
| `docker <target...>` / `k8s <pod...>` | — | One-command shortcuts wrapping `docker logs -f` and `kubectl logs -f` (auto-selects `k8s` profile) |
| `init` | — | Interactive wizard to generate `./log-sonifier.toml` |
| `check FILE` | — | Validate TOML syntax, regex rules, and numeric bounds (returns exit code `0` or `2`) |
| `-f`, `--follow FILE` | `[]` | Follow one or more files in real time (`tail -f` with rotation, UTF-16 BOM detection, and stereo panning; add `--from-start`, `--prefix-source`) |
| `--replay FILE` / `--speed N` | `None` / `1.0` | Replay historical logs (ISO-8601, Nginx/Apache CLF, Syslog, Unix epoch, UTF-16) at `Nx` speed |
| `--no-coalesce-traces` | `False` | Disable collapsing multi-line stack traces into a single acoustic error event |
| `--listen SPEC` | `None` | Listen for network logs (`udp:PORT`, `tcp:HOST:PORT`) |
| `--otlp [HOST:]PORT` | `None` | OpenTelemetry OTLP/HTTP JSON `/v1/logs` receiver (supports `gzip` payloads & `service.name`) |
| `--web [HOST:]PORT` | `None` | Start HTTP + SSE browser audio bridge (2D Stereo Service Radar, per-service Mute/Solo mixer, FFT/Scope, drone, Prometheus `/metrics`) |
| `--osc [HOST:]PORT` | `None` | Broadcast zero-dependency UDP OSC 1.0 messages (`/log_sonifier/event`, `/error_rate`, `/latency`) |
| `--profile NAME` | `ambient` | Built-in profile (`ambient`, `minimal`, `pentatonic`, `build`, `http`, `retro`, `k8s`, `database`) |
| `--rules PATH` | auto | Custom TOML rules (`./log-sonifier.toml` auto-discovered unless `--no-auto-config`; add `--hot-reload`) |
| `--explain` | `False` | Print per-line rule matching, suppression, and throttle diagnostics to `stderr` |
| `--ignore REGEX` | `[]` | Silence lines matching regex (repeatable) |
| `--scale NAME` | auto | Musical quantization (`none`, `pentatonic`, `minor`, `chromatic`) |
| `--timbre NAME` | `synth` | Procedural acoustic instrument (`synth`, `marimba`, `glass` FM bell, `kalimba` Karplus-Strong) |
| `--recovery-quiet SEC` | `10.0` | Play a peaceful ascending recovery chord after an incident remains error-free for `SEC` seconds (`0` to disable) |
| `--reverb FLOAT` | `0.2` | Ambient multi-tap reverb wet amount (`0.0`–`1.0`) |
| `--drone` | `False` | Subtle health-reactive ambient background drone pad |
| `--no-ducking` | `False` | Disable sidechain ducking during `ERROR`/`incident` alerts |
| `--anomaly-z FLOAT` | `3.0` | Z-score threshold for statistical latency spike chimes (`--no-anomaly` to disable) |
| `--novelty` / `--novelty-warmup N` | `False` / `20` | Learn recurring log templates automatically and chime on never-before-seen patterns after warm-up |
| `--idle-alert SEC` | `None` | Play a chime if log flow stalls for `SEC` seconds |
| `--heartbeat SEC` | `None` | Play a soft pulse every `SEC` seconds while logs flow healthily (`<5%` error rate) |
| `--webhook URL` / `--notify` | `None` | Rate-limited Slack/Discord JSON webhooks and desktop alerts on incidents/anomalies/stalls |
| `--report FILE` | `None` | Export session telemetry report (`.json` or `.md`) with `p50`/`p95`/`p99` latency, top error/warn signatures, and error density sparkline |
| `--record PATH` | `None` | Stream 16-bit PCM WAV directly to disk (O(1) RAM) |
| `--tui` / `--hold` | `False` | Full-screen Rich acoustic mixer (live stereo VU meters, `f` filter, `Space` pause, `i` timbre) with optional post-run hold |
| `--hud` / `--highlight` / `--keys` | `False` | Pinned sparkline HUD on `stderr`, ANSI log colorization, live hotkeys (`m`, `+`, `-`, `d`, `i`, `p`, `s`, `f`, `Space`, `n`, `t`) |
| `--completions SHELL` | `None` | Print tab-completion script for `bash`, `zsh`, `fish`, or `powershell` |
| `--test-sounds` / `--list-devices` | `False` | Audition active profile cues / list output audio devices |

## Shell Tab Completion

```bash
# Bash
eval "$(log-sonifier --completions bash)"

# Zsh
eval "$(log-sonifier --completions zsh)"

# PowerShell
log-sonifier --completions powershell | Out-String | Invoke-Expression
```

## Integrations & Examples

- Live zero-install browser playground (GitHub Pages): [`docs/index.html`](docs/index.html)
- Sidecar container build: [`Dockerfile`](Dockerfile) (`docker build -t log-sonifier . && docker run -p 8765:8765 -p 5514:5514/udp log-sonifier`)
- Docker Compose multi-service stack: [`examples/docker-compose.yml`](examples/docker-compose.yml)
- VS Code tasks template: [`examples/vscode-tasks.json`](examples/vscode-tasks.json)
- Deterministic WAV / MP4 showcase generator: [`scripts/make_demo.py`](scripts/make_demo.py)
- Reproducible animated showcase SVG generator: [`scripts/render_demo_svg.py`](scripts/render_demo_svg.py)

## Benchmark & Quality Checks

```bash
python scripts/benchmark.py --lines 20000
# Lines processed : 20,000
# Throughput      : ~36,900 lines/sec (~27 us/line overhead)

python -m pytest -v
python -m ruff check src tests scripts
python -m mypy src
```
