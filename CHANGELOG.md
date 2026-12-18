# Changelog

All notable changes to `log-sonifier` are documented in this file.

## [1.0.0] - 2026-12-18

### Added
- **Post-mortem log replay (`--replay FILE --speed N`):** Replays historical timestamped logs at `1x`–`20x` speed with capped idle gaps so engineers can scrub incidents by ear.
- **Multi-line stack trace coalescing:** Automatically collapses indented Python/Java/Go/Node traceback continuation lines into a single acoustic error event while forwarding every line verbatim (`--no-coalesce-traces` to disable).
- **Prometheus `/metrics` endpoint:** Exposes `log_sonifier_*` counters and `log_sonifier_last_latency_ms` gauge on `--web`.
- **Open-source community files:** `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, GitHub issue templates, and Mermaid architecture diagram in `README.md`.

### Fixed
- Resolved all cross-platform `mypy --strict` findings across Linux, Windows, and macOS (`rich.segment.ControlType`, `sys.platform` guards, typed stream writers).

## [0.3.0] - 2026-12-18

### Added
- Melodic arpeggio motifs (`synthesize_arpeggio`, `arpeggio_step_ms`).
- Health-reactive stereo ambient drone (`--drone`) and sidechain ducking (`--no-ducking`).
- Zero-ML Z-score statistical latency anomaly detector (`--anomaly-z`, `--no-anomaly`).
- Multi-file stereo orchestra (`--follow a.log --follow b.log --prefix-source`).
- UDP/TCP Syslog network listener (`--listen udp:5514`).
- Zero-dependency HTTP + SSE Web Audio browser bridge & oscilloscope (`--web`).
- Interactive config wizard (`log-sonifier init`), Slack/Discord webhooks (`--webhook`, `--notify`), JSON/Markdown telemetry reports (`--report`), shell tab completions (`--completions`), and Scoop/Homebrew/Docker/VS Code templates.

## [0.2.0] - 2026-12-18

### Added
- Pentatonic/minor/chromatic scale quantization (`--scale`), multi-tap ambient reverb (`--reverb`), equal-power stereo panning, LRU waveform synthesis cache, and O(1) streaming WAV writer.
- Structured JSON/logfmt log parsing, 6 built-in profiles (`ambient`, `minimal`, `pentatonic`, `build`, `http`, `retro`), ignore rules, auto-config discovery, hot-reload, and error-storm escalation.
- Command-wrapper mode (`run -- <cmd>`), file follower (`--follow`), idle dead-man's switch (`--idle-alert`), live sparkline HUD, ANSI `--highlight`, and runtime `--keys`.

## [0.1.0] - 2026-12-18

### Added
- Initial procedural NumPy ADSR synthesizer (`synth.py`), prioritized regex rule engine (`rules.py`), token-bucket throttler (`throttle.py`), non-blocking `sounddevice` worker (`player.py`), and pass-through CLI (`cli.py`).
