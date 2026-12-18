# `log-sonifier`

Real-time procedural ambient audio monitor for streaming terminal logs.

Pipe any long-running build, Docker container, or server log stream into `log-sonifier`. Every incoming line is forwarded verbatim to `stdout` (byte-for-byte pass-through, even with invalid UTF-8) while matched events are synthesized in real time into unobtrusive ambient tones.

### Why Procedural Synthesis Instead of Audio Files?

- **Zero external media assets:** No `.wav` or `.mp3` files to bundle, license, or load from disk—every soft click, minor warning interval, and error triad is synthesized on the fly using `numpy` sine/triangle oscillators and smooth ADSR envelopes.
- **Metric- and traffic-aware acoustics:** Numeric values like `latency=450ms` or `duration=480ms` shift tone pitch logarithmically along a musical range, and traffic bursts apply subtle tempo/pitch modulation without clipping (`[-1.0, 1.0]` soft-limited output).
- **Non-blocking & headless-safe:** Synthesis and polyphonic mixing run on a background thread (`threading` + `queue` + `sounddevice`), keeping `stdin -> stdout` throughput unblocked and degrading cleanly when no speaker device exists.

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
# Try immediately with the included fake log generator
python scripts/fake_logs.py | log-sonifier --profile ambient

# Live Rich status bar on stderr (events/min, error rate, last latency metric)
python scripts/fake_logs.py | log-sonifier --profile ambient --hud --summary

# Monitor Docker logs with lower volume
docker logs -f api-server | log-sonifier --volume 0.4

# Only hear warnings and errors
npm run build 2>&1 | log-sonifier --mute-normal

# Export a 16-bit PCM WAV recording without opening a speaker device
python scripts/fake_logs.py --duration 12 | log-sonifier --no-audio --record demo.wav --summary

# Use custom TOML rules (including custom [rules.metric] pitch ranges)
python scripts/fake_logs.py | log-sonifier --rules config/default_rules.toml
```

> **Windows PowerShell 5.1 tip:** Use `cmd /c` (or PowerShell 7+) for real-time line-by-line piping:
> ```powershell
> cmd /c ".venv\Scripts\python.exe -u scripts\fake_logs.py | .venv\Scripts\python.exe -m log_sonifier --profile ambient --hud --summary"
> ```

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--profile {ambient,minimal}` | `ambient` | Built-in acoustic profile |
| `--rules PATH` | `None` | Custom TOML rule definitions (overrides `--profile`) |
| `--volume FLOAT` | `0.6` | Master volume multiplier |
| `--rate-limit FLOAT` | `8.0` | Maximum non-error events per second |
| `--mute-normal` | `False` | Silence normal line clicks; keep `WARN` and `ERROR` cues |
| `--no-tempo-boost` | `False` | Disable adaptive pitch/duration modulation under bursts |
| `--no-metric-pitch` | `False` | Disable mapping `latency=..ms` / `duration=..ms` to pitch |
| `--record PATH` | `None` | Write synthesized audio timeline to a 16-bit PCM `.wav` file |
| `--no-audio` | `False` | Skip opening `sounddevice` output stream |
| `--hud` | `False` | Show a live `rich` status bar on `stderr` (never touches `stdout`) |
| `--summary` | `False` | Print session stats to `stderr` on exit |

## Creating a 15-Second Showcase Video (README Demo)

1. Generate a deterministic audio recording alongside a terminal screen capture:
   ```bash
   python scripts/fake_logs.py --duration 15 --seed 42 | log-sonifier --no-audio --hud --record demo.wav --summary
   ```
2. Mux your terminal screen recording (`terminal.mp4`) with `demo.wav` using `ffmpeg`:
   ```bash
   ffmpeg -i terminal.mp4 -i demo.wav -c:v copy -c:a aac -shortest demo_showcase.mp4
   ```

## Development & Quality Checks

```bash
python -m pytest -v
python -m ruff check src tests scripts
python -m mypy src
```
