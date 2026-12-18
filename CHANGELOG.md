# Changelog

All notable changes to `log-sonifier` are documented in this file.

## [2.0.1] - 2026-12-18

### Added
- **Built-in multi-service showcase (`log-sonifier demo`):** Self-contained 4-phase acoustic demo (`healthy` -> `latency drift` -> `incident burst` -> `recovery`) defaulting to the TUI console, marimba timbre, ambient drone, and novelty detector.

### Fixed
- **TUI stereo VU & tension gauges on Windows PowerShell 5.1:** Switched bar fill glyphs to crisp `━`/`─` lines to avoid legacy console `░` rendering artifacts, and added descriptive listening-endpoint hints (`--otlp`, `--listen`, `--follow`) to the TUI waiting state.

## [2.0.0] - 2026-12-18

### Added
- **OpenTelemetry OTLP/HTTP Log Receiver (`--otlp [HOST:]PORT`):** Zero-dependency `POST /v1/logs` JSON receiver (with `gzip` decompression) extracting `service.name`, `severityText`/`severityNumber`, `latency_ms`/`http.server.duration`, and HTTP status codes directly from OTel Collectors and SDKs.
- **Zero-Config Automatic Pattern Discovery (`--novelty`, `--novelty-warmup N`):** Drain-inspired streaming log template learner (`NoveltyDetector`) that silently learns baseline traffic and emits a bright two-note sparkle cue whenever a never-before-seen log template appears; exports `log_sonifier_novelties_total` and `log_sonifier_unique_templates` on Prometheus `/metrics`.
- **Web Bridge v3 — 2D Stereo Service Radar & Per-Service Mixer (`--web`):** Tracks discovered microservices (`api`, `billing`, `pg-primary`, followed filenames) on a live pulsing 2D pan/pitch radar and adds per-service **Mute (`M`)** and **Solo (`S`)** controls right in the browser.

## [1.2.0] - 2026-12-18

### Added
- **Procedural acoustic instrument timbres (`--timbre synth|marimba|glass|kalimba`):** Pure-NumPy FM glass bell (`generate_fm_bell`), wooden marimba bar (`generate_marimba_tone`), and vectorized Karplus-Strong plucked kalimba (`generate_karplus_strong`), plus live cycling via the `i` hotkey.
- **Post-incident recovery melody (`--recovery-quiet`):** Automatically plays a warm ascending C-major-9th arpeggio once an error storm (`incident`) stays error-free for the configured quiet window.
- **TUI v2 Studio Console (`--tui --hold`):** Adds real-time stereo L/R VU meters from `AudioMixer`, live log severity filtering (`f`: `all` → `warn+` → `error`), log scroll pause (`Space`), automatic exit summary, and `--hold` post-run inspection banner.
- **One-command Docker & Kubernetes shortcuts:** `log-sonifier docker <container>` and `log-sonifier k8s <pod>` wrap `docker logs -f` / `kubectl logs -f` directly.
- **Zero-install browser playground (`docs/index.html`) & production `Dockerfile`:** Interactive Web Audio demo hosted on GitHub Pages plus multi-stage container image for sidecar deployments.

## [1.1.0] - 2026-12-18

### Added
- **Full-screen interactive TUI acoustic console (`--tui`):** Built on `rich.layout` + `rich.live` (zero extra dependencies) with live mixer controls, stereo pan meter, drone tension gauge, rate sparkline, scrolling color-coded log feed, and live keyboard controls (`m`, `+`, `-`, `d`, `p`, `s`, `n`, `t`) while preserving piped `stdout`.
- **Live musical scale cycling (`s` hotkey / `AudioPlayer.cycle_scale()`):** Cycle `none` -> `pentatonic` -> `minor` -> `chromatic` without restarting the stream.
- **Animated DSP showcase graphic (`docs/assets/demo.svg`):** Reproducibly generated from real `numpy` ADSR waveforms via `scripts/render_demo_svg.py`.
- **Release artifact verification:** Added `twine check dist/*` to `.github/workflows/release.yml` for PyPI readiness.

## [1.0.0] - 2026-12-18

### Added
- **Post-mortem log replay (`--replay FILE --speed N`):** Replays historical logs (ISO-8601, Nginx/Apache CLF, RFC 3164 Syslog, JSON/logfmt Unix epochs, and UTF-16 BOM files) at `1x`–`20x` speed with capped idle gaps.
- **Multi-line stack trace coalescing:** Automatically collapses indented Python/Java/Go/Node traceback continuation lines into a single acoustic error event while forwarding every line verbatim (`--no-coalesce-traces` to disable).
- **Zero-dependency OSC 1.0 UDP output (`--osc HOST:PORT`):** Broadcasts `/log_sonifier/event`, `/log_sonifier/error_rate`, and `/log_sonifier/latency` for Sonic Pi, SuperCollider, TouchDesigner, VCV Rack, and DAWs.
- **New built-in profiles (`k8s`, `database`):** Tailored acoustic cues for Kubernetes pod lifecycles and database health/deadlocks.
- **Smart error deduplication & novelty boost:** Normalizes repeated error signatures so identical floods stay subdued while brand-new failure modes immediately stand out.
- **Command exit-code completion fanfare:** Plays an ascending major arpeggio on exit `0` or descending minor triad on non-zero exit for `run -- <cmd>` (`--no-exit-chime` to disable).
- **Rule validator (`log-sonifier check FILE`) & diagnostic mode (`--explain`):** Validates custom TOML rule files and explains per-line matching, suppression, and rate-limiting on `stderr`.
- **Healthy system heartbeat (`--heartbeat SECONDS`):** Gentle periodic reassurance pulse during healthy active streams (`<5%` error rate).
- **Upgraded Web Audio Bridge (`--web`):** Adds volume slider, FFT frequency spectrum / oscilloscope toggle, error-rate-synced browser ambient drone, connection status pill, test tone button, and Prometheus `/metrics`.
- **Enriched telemetry reports (`--report`):** Adds Top 5 normalized error & warning signatures and error-density sparkline timeline alongside `p50`/`p95`/`p99` latency.
- **Expanded live hotkeys (`--keys`):** Adds `d` (toggle ambient drone) and `p` (cycle built-in profiles) alongside `m`, `+`, `-`, `n`, `t`.
- **Open-source community files:** `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, GitHub issue templates, and Mermaid architecture diagram in `README.md`.

### Fixed
- Added automatic UTF-16 LE/BE and UTF-8 BOM decoding for both `--replay` and `--follow` (fixing Windows PowerShell 5.1 `>` redirected logs) as well as BOM-safe `stdin` rule matching.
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
