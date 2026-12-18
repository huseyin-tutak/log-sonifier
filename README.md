# `log-sonifier`

[![CI](https://github.com/huseyin-tutak/log-sonifier/actions/workflows/ci.yml/badge.svg)](https://github.com/huseyin-tutak/log-sonifier/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Typed: PEP 561](https://img.shields.io/badge/typing-typed-brightgreen.svg)](src/log_sonifier/py.typed)

Real-time procedural ambient audio monitor for streaming terminal logs.

Pipe any long-running build, Docker container, or server log stream into `log-sonifier`—or wrap commands directly with `log-sonifier run -- ...` or tail files with `--follow`. Every line is forwarded verbatim to `stdout` while matched events are synthesized in real time into unobtrusive, stereo ambient tones.

### Why Procedural Synthesis Instead of Audio Files?

- **Zero external media assets:** No `.wav` or `.mp3` files to bundle or license—every click, minor warning interval, major build chime, error triad, and incident chord is synthesized on the fly with `numpy` oscillators, smooth ADSR envelopes, optional pentatonic quantization, ambient reverb, and equal-power stereo panning.
- **Metric-, JSON-, and traffic-aware acoustics:** Captures `latency=450ms` / JSON `latency_ms` fields to map pitch musically, pans services spatially by name, adapts tempo under bursts, and escalates sustained error storms into distinct incident chords—always soft-limited to `[-1.0, 1.0]`.
- **Non-blocking, O(1) streaming WAV & headless-safe:** Synthesis and polyphonic stereo mixing run on a background thread (`threading` + `queue` + `sounddevice`) with an LRU waveform cache. Measured throughput exceeds **35,000 lines/sec (~27 µs/line overhead)**.

## Installation

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install -e ".[dev]"
# macOS / Linux
.venv/bin/pip install -e ".[dev]"
```

## Quick Start

```bash
# Command-wrapper mode (no pipe buffering even on Windows PowerShell 5.1; preserves exit code)
log-sonifier --profile pentatonic --hud --summary run -- python -u scripts/fake_logs.py

# Classic stdin pipe
docker logs -f api-server | log-sonifier --profile ambient --volume 0.5 --hud

# Follow a growing log file (tail -f with rotation/truncation support)
log-sonifier --follow app.log --idle-alert 30 --hud --highlight

# Audition all sounds of a profile in 2 seconds
log-sonifier --profile retro --test-sounds

# Build / test runner monitoring (bright major chord on PASSED, deep chord on FAILED)
log-sonifier --profile build run -- pytest -v

# Silence noisy healthchecks while keeping warnings & errors
docker logs -f api | log-sonifier --profile http --ignore "/healthz" --ignore "kube-probe"

# Stream stereo WAV recording without opening a speaker device
python scripts/make_demo.py --duration 12 --profile pentatonic --out demo.wav
```

## Built-in Profiles

| Profile | Description |
| :--- | :--- |
| `ambient` | Soft center sine clicks, right-panned minor third for `WARN`, warm A-minor triad for `ERROR` |
| `minimal` | Ultra-quiet, short cues for long background sessions |
| `pentatonic` | C-major pentatonic quantized ambient tones for zero ear fatigue |
| `build` | Bright C-major chord on `PASSED`/`BUILT`, warning interval on `SKIPPED`, deep triad on `FAILED` |
| `http` | HTTP status-code aware (`5xx` error, `4xx` warn, `2xx` click with latency pitch) |
| `retro` | 8-bit chiptune square/triangle waves |

## Key CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `run -- <cmd...>` | — | Wrap a command directly, streaming stdout/stderr in real time and returning its exit code |
| `-f`, `--follow FILE` | `None` | Follow a log file (`tail -f` style with rotation & truncation detection; add `--from-start`) |
| `--profile NAME` | `ambient` | Built-in profile (`ambient`, `minimal`, `pentatonic`, `build`, `http`, `retro`) |
| `--rules PATH` | auto | Custom TOML rules (`./log-sonifier.toml` auto-discovered unless `--no-auto-config`) |
| `--hot-reload` | `False` | Reload `--rules` TOML file automatically on disk edits |
| `--ignore REGEX` | `[]` | Silence lines matching regex (repeatable) |
| `--scale NAME` | auto | Musical quantization (`none`, `pentatonic`, `minor`, `chromatic`) |
| `--reverb FLOAT` | `0.2` | Ambient multi-tap reverb wet amount (`0.0`–`1.0`) |
| `--volume FLOAT` | `0.6` | Master volume multiplier (`0.0`–`2.0`) |
| `--rate-limit FLOAT` | `8.0` | Max non-error sound events per second |
| `--mute-normal` | `False` | Silence normal clicks; keep `WARN` / `ERROR` / `incident` cues |
| `--idle-alert SEC` | `None` | Play a soft reminder chime if log flow stalls for `SEC` seconds |
| `--list-devices` / `--device` | default | List or choose output audio device |
| `--test-sounds` | `False` | Audition active profile cues |
| `--record PATH` | `None` | Stream 16-bit PCM WAV directly to disk (O(1) RAM) |
| `--no-audio` / `--mono` | `False` | Disable speaker output / force mono instead of stereo |
| `--hud` | `False` | Pinned single-line `rich` status bar on `stderr` with live sparkline (`▁▂▄█`) |
| `--highlight` | `False` | ANSI colorize `WARN`/`ERROR`/`SUCCESS` lines on interactive TTY `stdout` |
| `--keys` | `False` | Enable live hotkeys (`m` mute, `+`/`-` volume, `n` toggle normal, `t` test sound) |
| `--summary` | `False` | Print session stats to `stderr` on exit |

## Benchmark & Quality Checks

```bash
python scripts/benchmark.py --lines 20000
# Lines processed : 20,000
# Throughput      : ~36,900 lines/sec (~27 us/line overhead)

python -m pytest -v
python -m ruff check src tests scripts
python -m mypy src
```
