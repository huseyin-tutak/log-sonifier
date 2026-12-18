"""Command-line interface, pass-through streamer, multi-file follower, network, and web bridge."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import BinaryIO, TextIO, cast

from log_sonifier import __version__
from log_sonifier.anomaly import AnomalyDetector
from log_sonifier.completions import SUPPORTED_SHELLS, generate_completions
from log_sonifier.demo import run_demo_stream
from log_sonifier.hotkeys import HotkeyListener, handle_hotkey
from log_sonifier.hud import LiveHUD, highlight_line_bytes
from log_sonifier.init_wizard import run_init_wizard
from log_sonifier.network import NetworkListener
from log_sonifier.notify import AlertNotifier
from log_sonifier.novelty import NoveltyDetector
from log_sonifier.osc import OSCSender
from log_sonifier.otlp import OTLPReceiver
from log_sonifier.player import AudioPlayer, list_audio_devices
from log_sonifier.replay import (
    StackTraceCoalescer,
    detect_file_encoding,
    replay_log_file,
)
from log_sonifier.report import SessionReport
from log_sonifier.rules import (
    PRIORITY_ERROR,
    PRIORITY_INCIDENT,
    PRIORITY_SUCCESS,
    VALID_PROFILES,
    RuleMatcher,
    SoundEvent,
    discover_config_path,
    load_rules_from_toml,
)
from log_sonifier.synth import (
    DEFAULT_SAMPLE_RATE,
    VALID_SCALES,
    VALID_TIMBRES,
    ScaleName,
)
from log_sonifier.throttle import EventThrottler, normalize_message_signature
from log_sonifier.tui import TuiConsole
from log_sonifier.web import WebBridgeServer


def _parse_device_arg(raw: str | None) -> int | str | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``log-sonifier`` CLI."""
    parser = argparse.ArgumentParser(
        prog="log-sonifier",
        description=(
            "Read streaming log lines from stdin, followed files, network sockets, or a wrapped "
            "command, pass them through to stdout, and synthesize procedural ambient audio cues."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="ambient",
        help="Built-in acoustic profile (default: ambient).",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        default=None,
        help="Path to a custom TOML rule file (overrides --profile).",
    )
    parser.add_argument(
        "--no-auto-config",
        action="store_true",
        help="Disable automatic discovery of ./log-sonifier.toml.",
    )
    parser.add_argument(
        "--hot-reload",
        action="store_true",
        help="Automatically reload --rules TOML file whenever it changes on disk.",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="REGEX",
        help="Regex pattern for noisy lines to silence (repeatable).",
    )
    parser.add_argument(
        "--no-structured",
        action="store_true",
        help="Disable automatic JSON / logfmt field extraction.",
    )
    parser.add_argument(
        "--volume",
        type=float,
        default=0.6,
        help="Master output volume multiplier, e.g. 0.0 to 1.5 (default: 0.6).",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=8.0,
        help="Maximum non-error sound events per second (default: 8.0).",
    )
    parser.add_argument(
        "--scale",
        choices=sorted(VALID_SCALES),
        default=None,
        help="Musical scale quantization for tone pitches (default: auto per profile).",
    )
    parser.add_argument(
        "--timbre",
        choices=VALID_TIMBRES,
        default="synth",
        help="Procedural instrument timbre: synth, marimba, glass (FM bell), or kalimba.",
    )
    parser.add_argument(
        "--recovery-quiet",
        type=float,
        default=10.0,
        metavar="SECONDS",
        help="Error-free seconds after an incident before playing recovery chord (0=off).",
    )
    parser.add_argument(
        "--reverb",
        type=float,
        default=0.2,
        help="Ambient reverb/echo wet level in [0.0, 1.0] (default: 0.2).",
    )
    parser.add_argument(
        "--drone",
        action="store_true",
        help="Enable a subtle health-reactive ambient background drone pad.",
    )
    parser.add_argument(
        "--no-ducking",
        action="store_true",
        help="Disable sidechain ducking of normal sounds during ERROR/incident alerts.",
    )
    parser.add_argument(
        "--mono",
        action="store_true",
        help="Output mono audio instead of stereo panning.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Output audio device ID or name substring (see --list-devices).",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available output audio devices and exit.",
    )
    parser.add_argument(
        "--mute-normal",
        action="store_true",
        help="Suppress soft clicks for normal log lines (only WARN/ERROR sound).",
    )
    parser.add_argument(
        "--no-tempo-boost",
        action="store_true",
        help="Disable subtle pitch/tempo modulation under high log rates.",
    )
    parser.add_argument(
        "--no-metric-pitch",
        action="store_true",
        help="Disable mapping numeric metrics (e.g. latency=450ms) to tone pitch.",
    )
    parser.add_argument(
        "--anomaly-z",
        type=float,
        default=3.0,
        help="Z-score threshold for statistical latency spike detection (default: 3.0).",
    )
    parser.add_argument(
        "--no-anomaly",
        action="store_true",
        help="Disable statistical Z-score latency anomaly detection.",
    )
    parser.add_argument(
        "--novelty",
        action="store_true",
        help="Learn log templates automatically and chime on never-before-seen patterns.",
    )
    parser.add_argument(
        "--novelty-warmup",
        type=int,
        default=20,
        metavar="N",
        help="Initial baseline lines learned silently before --novelty chimes (default: 20).",
    )
    parser.add_argument(
        "--idle-alert",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Play a gentle chime if no log lines arrive for SECONDS (dead-man's switch).",
    )
    parser.add_argument(
        "--heartbeat",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Play a soft pulse every SECONDS while logs flow healthily (<5%% errors).",
    )
    parser.add_argument(
        "-f",
        "--follow",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="Tail one or more log files in real time (repeatable for stereo multi-source).",
    )
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="When using --follow, read existing file content from the beginning.",
    )
    parser.add_argument(
        "--prefix-source",
        action="store_true",
        help="Prefix output lines with [filename] when following multiple files.",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        metavar="FILE",
        help="Replay a timestamped historical log file acoustically (post-mortem scrubbing).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier for --replay (e.g. 5.0 or 10.0; default: 1.0).",
    )
    parser.add_argument(
        "--no-coalesce-traces",
        action="store_true",
        help="Disable collapsing multi-line stack traces into a single acoustic error event.",
    )
    parser.add_argument(
        "--listen",
        default=None,
        metavar="PROTO:[HOST:]PORT",
        help="Listen for incoming network logs (e.g. udp:5514 or tcp:0.0.0.0:5514).",
    )
    parser.add_argument(
        "--otlp",
        default=None,
        metavar="[HOST:]PORT",
        help="Start an OpenTelemetry OTLP/HTTP JSON /v1/logs receiver (e.g. 127.0.0.1:4318).",
    )
    parser.add_argument(
        "--web",
        default=None,
        metavar="[HOST:]PORT",
        help="Start a live browser audio bridge & oscilloscope dashboard (e.g. 127.0.0.1:8765).",
    )
    parser.add_argument(
        "--osc",
        default=None,
        metavar="[HOST:]PORT",
        help="Broadcast live OSC 1.0 UDP events for Sonic Pi, SuperCollider, or DAWs.",
    )
    parser.add_argument(
        "--webhook",
        default=None,
        metavar="URL",
        help="POST JSON alerts to a Slack/Discord/generic webhook on incidents or stalls.",
    )
    parser.add_argument(
        "--notify",
        action="store_true",
        help="Emit desktop notifications on incidents or idle stalls.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        metavar="FILE",
        help="Write a session telemetry report (.json or .md) with p50/p95/p99 latency on exit.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Print per-line rule match, suppression, and throttle diagnostics to stderr.",
    )
    parser.add_argument(
        "--no-exit-chime",
        action="store_true",
        help="Disable the automatic success/failure fanfare when `run -- <cmd>` exits.",
    )
    parser.add_argument(
        "--test-sounds",
        action="store_true",
        help="Audition the active profile's normal, latency, warn, error, and incident sounds.",
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        help="Export synthesized audio stream to a 16-bit PCM WAV file.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable live speaker playback (useful with --record, --web, or headless CI).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help=f"Audio sample rate in Hz (default: {DEFAULT_SAMPLE_RATE}).",
    )
    parser.add_argument(
        "--hud",
        action="store_true",
        help="Show a live Rich status bar (sparkline, events/min, error rate) on stderr.",
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="Launch a full-screen interactive Rich acoustic mixer & log console on stderr.",
    )
    parser.add_argument(
        "--hold",
        action="store_true",
        help="Keep the --tui screen open after the stream ends until a key is pressed.",
    )
    parser.add_argument(
        "--highlight",
        action="store_true",
        help="Colorize WARN/ERROR/SUCCESS lines with ANSI codes on interactive TTY stdout.",
    )
    parser.add_argument(
        "--keys",
        action="store_true",
        help=(
            "Enable live keyboard shortcuts "
            "(m=mute, +/-=vol, n=normal, d=drone, p=profile, s=scale, t=test)."
        ),
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a concise session summary to stderr when the stream closes.",
    )
    parser.add_argument(
        "--completions",
        choices=SUPPORTED_SHELLS,
        default=None,
        help="Print a shell tab-completion script and exit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _build_init_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="log-sonifier init",
        description="Interactively create a log-sonifier.toml configuration file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("log-sonifier.toml"),
        help="Destination TOML path (default: log-sonifier.toml).",
    )
    parser.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="pentatonic",
        help="Base profile to seed rules from (default: pentatonic).",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        help="Regex pattern to ignore (repeatable).",
    )
    parser.add_argument(
        "--mute-normal",
        action="store_true",
        help="Omit normal line click rule from generated config.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Write config immediately using flags without prompting.",
    )
    return parser


def _build_check_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="log-sonifier check",
        description="Validate a TOML rule file and report compiled rules.",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the TOML rule file to validate.",
    )
    return parser


def _build_demo_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="log-sonifier demo",
        description="Launch a self-contained acoustic showcase (kalimba + drone + TUI).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=15.0,
        help="Showcase duration in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default="pentatonic",
        help="Acoustic profile for the showcase (default: pentatonic).",
    )
    parser.add_argument(
        "--timbre",
        choices=VALID_TIMBRES,
        default="kalimba",
        help="Instrument timbre for the showcase (default: kalimba).",
    )
    parser.add_argument(
        "--web",
        default=None,
        metavar="[HOST:]PORT",
        help="Also start the Web Audio bridge & 2D Stereo Radar (e.g. 127.0.0.1:8765).",
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        help="Use compact HUD instead of full-screen TUI.",
    )
    parser.add_argument(
        "--no-drone",
        action="store_true",
        help="Disable the ambient background drone pad.",
    )
    parser.add_argument(
        "--no-hold",
        action="store_true",
        help="Exit immediately when the demo finishes instead of waiting for a key press.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable live speaker playback.",
    )
    return parser


def _run_check_config(config_path: Path, *, out_stream: TextIO, err_stream: TextIO) -> int:
    try:
        rules = load_rules_from_toml(config_path)
    except (OSError, ValueError, tomllib.TOMLDecodeError, re.error) as exc:
        err_stream.write(f"[log-sonifier] Invalid config {config_path}: {exc}\n")
        err_stream.flush()
        return 2

    ignore_count = sum(1 for r in rules if r.ignore)
    active_count = len(rules) - ignore_count
    kinds = sorted({r.kind for r in rules if not r.ignore})
    out_stream.write(
        f"OK: {config_path} ({active_count} active rule(s), {ignore_count} ignore rule(s); "
        f"kinds={', '.join(kinds) if kinds else 'none'})\n"
    )
    out_stream.flush()
    return 0


def _build_exit_chime(exit_code: int) -> SoundEvent:
    """Build an ascending major fanfare on exit 0 or a low descending minor triad on failure."""
    if exit_code == 0:
        return SoundEvent(
            kind="success",
            pitch_hz=523.25,  # C5 -> E5 -> G5 -> C6
            chord_pitches_hz=(659.25, 783.99, 1046.5),
            duration_ms=150.0,
            gain=0.30,
            waveform="sine",
            priority=PRIORITY_SUCCESS,
            pan=0.0,
            arpeggio_step_ms=45.0,
        )
    return SoundEvent(
        kind="error",
        pitch_hz=196.0,  # G3 -> Eb3 -> C3
        chord_pitches_hz=(155.56, 130.81),
        duration_ms=240.0,
        gain=0.45,
        waveform="triangle",
        priority=PRIORITY_ERROR,
        pan=0.0,
        arpeggio_step_ms=55.0,
    )


def _split_run_command(argv: Sequence[str]) -> tuple[list[str], list[str] | None]:
    """Split ``run [--] <cmd...>``, ``docker <target...>``, or ``k8s <pod...>`` shortcuts."""
    args = list(argv)
    if not any(tok in ("run", "docker", "k8s") for tok in args):
        return args, None

    options_with_value = {
        "--profile",
        "--rules",
        "--ignore",
        "--volume",
        "--rate-limit",
        "--scale",
        "--timbre",
        "--recovery-quiet",
        "--reverb",
        "--device",
        "--anomaly-z",
        "--novelty-warmup",
        "--idle-alert",
        "--heartbeat",
        "-f",
        "--follow",
        "--replay",
        "--speed",
        "--listen",
        "--otlp",
        "--web",
        "--osc",
        "--webhook",
        "--report",
        "--record",
        "--sample-rate",
        "--completions",
    }
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in options_with_value:
            i += 2
            continue
        if tok == "run":
            cli_args = args[:i]
            cmd = args[i + 1 :]
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            return cli_args, cmd
        if tok == "docker":
            cli_args = args[:i]
            target = args[i + 1 :]
            if not target:
                return cli_args, []
            return cli_args, ["docker", "logs", "-f", *target]
        if tok == "k8s":
            cli_args = args[:i]
            target = args[i + 1 :]
            if not target:
                return cli_args, []
            if "--profile" not in cli_args and "--rules" not in cli_args:
                cli_args = [*cli_args, "--profile", "k8s"]
            return cli_args, ["kubectl", "logs", "-f", *target]
        i += 1
    return args, None


def _render_summary(
    err_stream: TextIO,
    lines_read: int,
    throttler: EventThrottler,
    player: AudioPlayer,
    recorded_path: Path | None,
    anomalies: int = 0,
    novelties: int = 0,
    report_path: Path | None = None,
) -> None:
    stats = throttler.stats
    summary = (
        f"[log-sonifier] lines={lines_read} matched={stats.total_seen} "
        f"played={player.synthesized_events} throttled={stats.total_dropped} "
        f"warns={stats.warn_seen} errors={stats.error_seen}"
    )
    if stats.incident_emitted > 0:
        summary += f" incidents={stats.incident_emitted}"
    if stats.recovery_emitted > 0:
        summary += f" recoveries={stats.recovery_emitted}"
    if anomalies > 0:
        summary += f" anomalies={anomalies}"
    if novelties > 0:
        summary += f" novelties={novelties}"
    if recorded_path is not None:
        summary += f" wav={recorded_path}"
    if report_path is not None:
        summary += f" report={report_path}"

    try:
        from rich.console import Console

        Console(file=err_stream, highlight=False, markup=False).print(
            summary, style="dim cyan"
        )
    except Exception:
        err_stream.write(summary + "\n")
        err_stream.flush()


def _audio_mode_label(
    player: AudioPlayer,
    web_bridge: WebBridgeServer | None,
    osc_sender: OSCSender | None = None,
) -> str:
    parts: list[str] = []
    if player.audio_available:
        parts.append("LIVE")
    if player.record_path is not None:
        parts.append("REC")
    if web_bridge is not None:
        parts.append("WEB")
    if osc_sender is not None:
        parts.append("OSC")
    if player.drone is not None:
        parts.append("DRONE")
    return "+".join(parts) if parts else "SILENT"


def _emit_device_list(out_stream: TextIO) -> int:
    devices = list_audio_devices()
    if not devices:
        out_stream.write("No output audio devices found.\n")
        out_stream.flush()
        return 0
    for dev in devices:
        marker = "*" if dev["is_default"] else " "
        sr_raw = dev["default_samplerate"]
        sr_hz = int(sr_raw) if isinstance(sr_raw, (int, float)) else DEFAULT_SAMPLE_RATE
        out_stream.write(
            f"{marker} [{dev['id']}] {dev['name']} (ch={dev['channels']}, sr={sr_hz}Hz)\n"
        )
    out_stream.flush()
    return 0


def _run_sound_preview(
    *,
    matcher: RuleMatcher,
    player: AudioPlayer,
    err_stream: TextIO,
    realtime: bool,
) -> int:
    cues: list[tuple[str, SoundEvent]] = []
    for label, sample_line in (
        ("normal (low latency)", "INFO GET /health 200 OK latency=8ms"),
        ("normal (high latency)", "INFO GET /report 200 OK latency=440ms"),
        ("warn", "WARNING slow query detected duration=480ms"),
        ("error", "ERROR database connection refused"),
    ):
        ev = matcher.match(sample_line)
        if ev is not None:
            cues.append((label, ev))

    cues.append(
        (
            "incident (error storm motif)",
            SoundEvent(
                kind="incident",
                pitch_hz=164.81,
                chord_pitches_hz=(130.81, 110.0),
                duration_ms=260.0,
                gain=0.55,
                waveform="triangle",
                priority=PRIORITY_INCIDENT,
                arpeggio_step_ms=48.0,
            ),
        )
    )

    for label, event in cues:
        err_stream.write(
            f"[log-sonifier] preview: {label} "
            f"(pitch={event.pitch_hz:.1f}Hz, dur={event.duration_ms:.0f}ms, pan={event.pan:+.2f})\n"
        )
        err_stream.flush()
        player.submit(event)
        if realtime:
            extra = (event.arpeggio_step_ms * max(0, len(event.frequencies_hz) - 1)) / 1000.0
            time.sleep(max(0.28, (event.duration_ms / 1000.0) + extra + 0.14))
    return 0


class _StreamProcessor:
    """Thread-safe line-processing core used by stdin, multi-file --follow, --listen, and run."""

    def __init__(
        self,
        *,
        out_stream: TextIO | BinaryIO,
        matcher: RuleMatcher,
        throttler: EventThrottler,
        player: AudioPlayer,
        hud: LiveHUD | None = None,
        tui: TuiConsole | None = None,
        anomaly_detector: AnomalyDetector | None = None,
        novelty_detector: NoveltyDetector | None = None,
        report: SessionReport | None = None,
        notifier: AlertNotifier | None = None,
        web_bridge: WebBridgeServer | None = None,
        osc_sender: OSCSender | None = None,
        coalesce_traces: bool = True,
        highlight: bool = False,
        hot_reload: bool = False,
        explain: bool = False,
        err_stream: TextIO | None = None,
    ) -> None:
        self._out_stream = out_stream
        self._out_buf = getattr(out_stream, "buffer", None)
        self._err_stream = err_stream if err_stream is not None else sys.stderr
        self._matcher = matcher
        self._throttler = throttler
        self._player = player
        self._hud = hud
        self._tui = tui
        self._anomaly = anomaly_detector
        self._novelty = novelty_detector
        self._report = report
        self._notifier = notifier
        self._web = web_bridge
        self._osc = osc_sender
        self._coalescer = StackTraceCoalescer(enabled=coalesce_traces)
        stdout_tty = bool(getattr(out_stream, "isatty", lambda: False)())
        self._suppress_stdout = tui is not None and stdout_tty
        self._highlight = highlight and stdout_tty and not self._suppress_stdout
        self._hot_reload = hot_reload
        self._explain = explain
        self._last_reload_check = time.monotonic()
        self._lock = threading.Lock()
        self.lines_read: int = 0
        self.last_metric_ms: float | None = None

    def metrics_snapshot(self) -> dict[str, float]:
        """Return current counters formatted for the Prometheus ``/metrics`` endpoint."""
        with self._lock:
            stats = self._throttler.stats
            data: dict[str, float] = {
                "log_sonifier_lines_total": float(self.lines_read),
                "log_sonifier_events_played_total": float(self._player.synthesized_events),
                "log_sonifier_events_throttled_total": float(stats.total_dropped),
                "log_sonifier_warnings_total": float(stats.warn_seen),
                "log_sonifier_errors_total": float(stats.error_seen),
                "log_sonifier_incidents_total": float(stats.incident_emitted),
                "log_sonifier_anomalies_total": float(
                    self._anomaly.anomalies_detected if self._anomaly is not None else 0
                ),
                "log_sonifier_novelties_total": float(
                    self._novelty.novelties_detected if self._novelty is not None else 0
                ),
                "log_sonifier_unique_templates": float(
                    self._novelty.unique_templates if self._novelty is not None else 0
                ),
            }
            if self.last_metric_ms is not None:
                data["log_sonifier_last_latency_ms"] = float(self.last_metric_ms)
            return data

    def _maybe_reload_rules(self) -> None:
        if not self._hot_reload:
            return
        now = time.monotonic()
        if (now - self._last_reload_check) >= 1.0:
            self._last_reload_check = now
            self._matcher.reload_if_changed()

    def _emit_explain(self, message: str) -> None:
        if not self._explain:
            return
        if self._hud is not None:
            self._hud.clear_line()
        self._err_stream.write(f"[explain] {message}\n")
        self._err_stream.flush()

    def _dispatch_event(
        self,
        event: SoundEvent | None,
        text_line: str,
        match_reason: str,
        pan_override: float | None = None,
        service_override: str | None = None,
    ) -> None:
        if event is None:
            if self._tui is not None:
                self._tui.push_line(text_line, kind=None, pitch_hz=None)
            self._emit_explain(f"status=SKIPPED reason={match_reason}")
            return

        eff_pan = pan_override if (pan_override is not None and event.pan == 0.0) else event.pan
        eff_svc = event.service if event.service is not None else service_override
        if eff_pan != event.pan or eff_svc != event.service:
            event = SoundEvent(
                kind=event.kind,
                pitch_hz=event.pitch_hz,
                duration_ms=event.duration_ms,
                gain=event.gain,
                waveform=event.waveform,
                priority=event.priority,
                chord_pitches_hz=event.chord_pitches_hz,
                metric_value=event.metric_value,
                pan=eff_pan,
                arpeggio_step_ms=event.arpeggio_step_ms,
                service=eff_svc,
            )

        error_ratio = (
            self._throttler.stats.error_seen / self.lines_read if self.lines_read > 0 else 0.0
        )

        if self._novelty is not None:
            nov_hit = self._novelty.observe_line(text_line)
            if nov_hit is not None:
                nov_ev = NoveltyDetector.build_event(
                    nov_hit, pan=event.pan, service=event.service
                )
                self._player.submit(nov_ev)
                if self._web is not None:
                    self._web.publish(
                        nov_ev, line_preview=text_line.strip(), error_rate=error_ratio
                    )
                if self._osc is not None:
                    self._osc.send_event(nov_ev)
                if self._tui is not None:
                    self._tui.push_line(
                        f"[NOVEL #{nov_hit.unique_templates}] {text_line.strip()}",
                        kind="novelty",
                        pitch_hz=nov_ev.pitch_hz,
                        pan=nov_ev.pan,
                    )

        if self._report is not None and event.kind in ("error", "incident", "warn"):
            self._report.record_signature(event.kind, text_line)

        if event.metric_value is not None:
            self.last_metric_ms = event.metric_value
            if self._osc is not None:
                self._osc.send_latency(event.metric_value)
            if self._report is not None:
                self._report.record_latency(event.metric_value)
            if self._anomaly is not None:
                hit = self._anomaly.observe_metric(event.metric_value)
                if hit is not None:
                    if self._report is not None:
                        self._report.record_anomaly()
                    anom_ev = AnomalyDetector.build_event(hit, pan=event.pan)
                    self._player.submit(anom_ev)
                    if self._web is not None:
                        self._web.publish(
                            anom_ev, line_preview=text_line.strip(), error_rate=error_ratio
                        )
                    if self._osc is not None:
                        self._osc.send_event(anom_ev)
                    if self._notifier is not None:
                        self._notifier.notify(
                            "anomaly",
                            "log-sonifier anomaly",
                            f"Latency spike {hit.value:.1f}ms (z={hit.z_score:.1f}, "
                            f"mean={hit.mean:.1f}ms)",
                            metadata={"value_ms": hit.value, "z_score": hit.z_score},
                        )

        sig = (
            normalize_message_signature(text_line)
            if event.priority >= PRIORITY_ERROR
            else None
        )
        permitted = self._throttler.process(event, signature=sig)
        if self.lines_read > 0:
            error_ratio = self._throttler.stats.error_seen / self.lines_read
            self._player.set_error_rate(error_ratio)
            if self._osc is not None:
                self._osc.send_error_rate(error_ratio)

        if permitted is not None:
            self._player.submit(permitted)
            if self._tui is not None:
                self._tui.push_line(
                    text_line,
                    kind=permitted.kind,
                    pitch_hz=permitted.pitch_hz,
                    pan=permitted.pan,
                )
            if self._web is not None:
                self._web.publish(
                    permitted, line_preview=text_line.strip(), error_rate=error_ratio
                )
            if self._osc is not None:
                self._osc.send_event(permitted)
            if permitted.kind == "incident" and self._notifier is not None:
                self._notifier.notify(
                    "incident",
                    "log-sonifier incident",
                    f"Error storm detected: {text_line.strip()[:160]}",
                    metadata={"errors": self._throttler.stats.error_seen},
                )
            self._emit_explain(
                f"status=PLAYED {match_reason} kind={permitted.kind} "
                f"pitch={permitted.pitch_hz:.1f}Hz dur={permitted.duration_ms:.0f}ms "
                f"pan={permitted.pan:+.2f}"
            )
        else:
            if self._tui is not None:
                self._tui.push_line(text_line, kind=event.kind, pitch_hz=None)
            self._emit_explain(
                f"status=THROTTLED {match_reason} kind={event.kind} "
                f"pitch={event.pitch_hz:.1f}Hz"
            )

    def process_bytes(
        self,
        raw_line: bytes,
        *,
        source_prefix: bytes | None = None,
        pan_override: float | None = None,
        service_override: str | None = None,
    ) -> None:
        with self._lock:
            self.lines_read += 1
            self._maybe_reload_rules()
            self._player.notify_activity()

            text_line = raw_line.decode("utf-8", errors="replace")
            suppressed = self._coalescer.should_suppress(text_line)
            if suppressed:
                event, reason = None, "suppressed(stack-trace)"
            else:
                event, reason = self._matcher.match_with_reason(text_line)
            kind: str | None = event.kind if event is not None else None

            if self._hud is not None:
                self._hud.clear_line()

            if not self._suppress_stdout:
                out_line = source_prefix + raw_line if source_prefix else raw_line
                to_write = highlight_line_bytes(out_line, kind) if self._highlight else out_line
                if self._out_buf is not None:
                    self._out_buf.write(to_write)
                    self._out_buf.flush()
                else:
                    decoded_out = to_write.decode("utf-8", errors="replace")
                    cast(TextIO, self._out_stream).write(decoded_out)
                    self._out_stream.flush()

            self._dispatch_event(
                event,
                text_line,
                reason,
                pan_override=pan_override,
                service_override=service_override,
            )
            self._update_hud(force=False)

    def process_text(self, line: str, *, pan_override: float | None = None) -> None:
        with self._lock:
            self.lines_read += 1
            self._maybe_reload_rules()
            self._player.notify_activity()

            suppressed = self._coalescer.should_suppress(line)
            if suppressed:
                event, reason = None, "suppressed(stack-trace)"
            else:
                event, reason = self._matcher.match_with_reason(line)
            kind: str | None = event.kind if event is not None else None

            if self._hud is not None:
                self._hud.clear_line()

            if not self._suppress_stdout:
                text_out = cast(TextIO, self._out_stream)
                if self._highlight and kind is not None:
                    highlighted = highlight_line_bytes(line.encode("utf-8"), kind).decode("utf-8")
                    text_out.write(highlighted)
                else:
                    text_out.write(line)
                text_out.flush()

            self._dispatch_event(event, line, reason, pan_override=pan_override)
            self._update_hud(force=False)

    def _update_hud(self, *, force: bool, status_banner: str | None = None) -> None:
        mode_label = _audio_mode_label(self._player, self._web, self._osc)
        if self._hud is not None:
            self._hud.update(
                lines_read=self.lines_read,
                rate_lps=self._throttler.current_rate_lps,
                stats=self._throttler.stats,
                played_events=self._player.synthesized_events,
                last_metric_ms=self.last_metric_ms,
                history=self._throttler.rate_history(10),
                muted=self._player.muted,
                volume=self._player.volume,
                profile=self._matcher.profile_name,
                audio_mode=mode_label,
                force=force,
            )
        if self._tui is not None:
            self._tui.update(
                profile=self._matcher.profile_name,
                audio_mode=mode_label,
                scale=self._player.scale,
                timbre=self._player.timbre,
                volume=self._player.volume,
                muted=self._player.muted,
                drone_on=self._player.drone is not None,
                drone_tension=self._player.drone.tension if self._player.drone is not None else 0.0,
                normal_muted=self._matcher.mute_normal,
                reverb=self._player.reverb,
                lines_read=self.lines_read,
                rate_lps=self._throttler.current_rate_lps,
                stats=self._throttler.stats,
                played_events=self._player.synthesized_events,
                vu_levels=self._player.vu_levels,
                anomalies=(
                    self._anomaly.anomalies_detected if self._anomaly is not None else 0
                ),
                last_metric_ms=self.last_metric_ms,
                history=self._throttler.rate_history(14),
                status_banner=status_banner,
                force=force,
            )

    def refresh_ui(self, *, status_banner: str | None = None) -> None:
        """Force an immediate HUD/TUI repaint (used after live hotkey changes or finish)."""
        with self._lock:
            self._update_hud(force=True, status_banner=status_banner)

    def finish(self) -> None:
        with self._lock:
            self._update_hud(force=True)


def stream_logs(
    *,
    in_stream: TextIO | BinaryIO,
    out_stream: TextIO | BinaryIO,
    matcher: RuleMatcher,
    throttler: EventThrottler,
    player: AudioPlayer,
    hud: LiveHUD | None = None,
    anomaly_detector: AnomalyDetector | None = None,
    report: SessionReport | None = None,
    notifier: AlertNotifier | None = None,
    web_bridge: WebBridgeServer | None = None,
    coalesce_traces: bool = True,
    highlight: bool = False,
    hot_reload: bool = False,
    processor: _StreamProcessor | None = None,
) -> int:
    """Pass every line from ``in_stream`` to ``out_stream`` unchanged while sonifying events."""
    proc = (
        processor
        if processor is not None
        else _StreamProcessor(
            out_stream=out_stream,
            matcher=matcher,
            throttler=throttler,
            player=player,
            hud=hud,
            anomaly_detector=anomaly_detector,
            report=report,
            notifier=notifier,
            web_bridge=web_bridge,
            coalesce_traces=coalesce_traces,
            highlight=highlight,
            hot_reload=hot_reload,
        )
    )
    in_buf = getattr(in_stream, "buffer", None)
    if in_buf is not None:
        while True:
            raw_line = in_buf.readline()
            if not raw_line:
                break
            proc.process_bytes(raw_line)
    else:
        for line in in_stream:
            if isinstance(line, bytes):
                proc.process_bytes(line)
            else:
                proc.process_text(line)

    proc.finish()
    return proc.lines_read


def _open_tail_file(path: Path) -> tuple[BinaryIO | TextIO, str | None]:
    enc = detect_file_encoding(path)
    if enc is not None:
        return cast(TextIO, path.open("r", encoding=enc, errors="replace")), enc
    return cast(BinaryIO, path.open("rb")), None


def _tail_single_file(
    path: Path,
    proc: _StreamProcessor,
    *,
    from_start: bool,
    poll_interval_s: float,
    source_prefix: bytes | None,
    pan_override: float | None,
    stop_predicate: Callable[[], bool] | None,
) -> None:
    while not path.exists():
        if stop_predicate is not None and stop_predicate():
            return
        time.sleep(poll_interval_s)

    fh, enc = _open_tail_file(path)
    try:
        st = os.fstat(fh.fileno())
        file_id = (st.st_dev, st.st_ino)
        last_size = st.st_size
        if not from_start:
            fh.seek(0, os.SEEK_END)

        while True:
            if stop_predicate is not None and stop_predicate():
                break

            line_data = fh.readline()
            if line_data:
                raw_bytes = (
                    line_data.encode("utf-8") if isinstance(line_data, str) else line_data
                )
                proc.process_bytes(
                    raw_bytes,
                    source_prefix=source_prefix,
                    pan_override=pan_override,
                    service_override=path.stem,
                )
                try:
                    last_size = max(last_size, path.stat().st_size)
                except OSError:
                    pass
                continue

            try:
                cur_st = path.stat()
                cur_id = (cur_st.st_dev, cur_st.st_ino)
                if cur_id != file_id:
                    fh.close()
                    fh, enc = _open_tail_file(path)
                    file_id = cur_id
                    last_size = cur_st.st_size
                    continue
                if cur_st.st_size < last_size:
                    fh.close()
                    fh, enc = _open_tail_file(path)
                    last_size = cur_st.st_size
                    continue
                if last_size == 0 and cur_st.st_size > 0 and enc is None:
                    detected = detect_file_encoding(path)
                    if detected is not None:
                        fh.close()
                        fh, enc = _open_tail_file(path)
                        last_size = cur_st.st_size
                        continue
                last_size = cur_st.st_size
            except OSError:
                pass

            time.sleep(poll_interval_s)
    finally:
        fh.close()


def follow_file(
    path: Path,
    *,
    out_stream: TextIO | BinaryIO,
    matcher: RuleMatcher,
    throttler: EventThrottler,
    player: AudioPlayer,
    hud: LiveHUD | None = None,
    from_start: bool = False,
    poll_interval_s: float = 0.05,
    highlight: bool = False,
    hot_reload: bool = False,
    stop_predicate: Callable[[], bool] | None = None,
) -> int:
    """Follow a single growing log file (``tail -f`` style) with truncation/rotation handling."""
    return follow_files(
        [path],
        out_stream=out_stream,
        matcher=matcher,
        throttler=throttler,
        player=player,
        hud=hud,
        from_start=from_start,
        poll_interval_s=poll_interval_s,
        highlight=highlight,
        hot_reload=hot_reload,
        stop_predicate=stop_predicate,
    )


def follow_files(
    paths: Sequence[Path],
    *,
    out_stream: TextIO | BinaryIO,
    matcher: RuleMatcher,
    throttler: EventThrottler,
    player: AudioPlayer,
    hud: LiveHUD | None = None,
    anomaly_detector: AnomalyDetector | None = None,
    report: SessionReport | None = None,
    notifier: AlertNotifier | None = None,
    web_bridge: WebBridgeServer | None = None,
    from_start: bool = False,
    prefix_source: bool = False,
    poll_interval_s: float = 0.05,
    coalesce_traces: bool = True,
    highlight: bool = False,
    hot_reload: bool = False,
    stop_predicate: Callable[[], bool] | None = None,
    processor: _StreamProcessor | None = None,
) -> int:
    """Follow one or more log files concurrently, assigning distinct stereo pan positions."""
    proc = (
        processor
        if processor is not None
        else _StreamProcessor(
            out_stream=out_stream,
            matcher=matcher,
            throttler=throttler,
            player=player,
            hud=hud,
            anomaly_detector=anomaly_detector,
            report=report,
            notifier=notifier,
            web_bridge=web_bridge,
            coalesce_traces=coalesce_traces,
            highlight=highlight,
            hot_reload=hot_reload,
        )
    )

    if len(paths) == 1:
        _tail_single_file(
            paths[0],
            proc,
            from_start=from_start,
            poll_interval_s=poll_interval_s,
            source_prefix=f"[{paths[0].name}] ".encode() if prefix_source else None,
            pan_override=None,
            stop_predicate=stop_predicate,
        )
        proc.finish()
        return proc.lines_read

    stop_event = threading.Event()

    def _should_stop() -> bool:
        return stop_event.is_set() or (stop_predicate is not None and stop_predicate())

    threads: list[threading.Thread] = []
    n = len(paths)
    for idx, file_path in enumerate(paths):
        # Spread sources evenly across the stereo field from -0.75 (left) to +0.75 (right).
        pan = round(-0.75 + (1.5 * idx / (n - 1)), 3)
        prefix = f"[{file_path.name}] ".encode() if prefix_source else None
        t = threading.Thread(
            target=_tail_single_file,
            args=(file_path, proc),
            kwargs={
                "from_start": from_start,
                "poll_interval_s": poll_interval_s,
                "source_prefix": prefix,
                "pan_override": pan,
                "stop_predicate": _should_stop,
            },
            name=f"log-sonifier-follow-{idx}",
            daemon=True,
        )
        t.start()
        threads.append(t)

    try:
        while any(t.is_alive() for t in threads):
            if _should_stop():
                stop_event.set()
                break
            time.sleep(poll_interval_s)
    except KeyboardInterrupt:
        stop_event.set()
        raise
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=0.5)
        proc.finish()

    return proc.lines_read


def run_wrapped_command(
    command: Sequence[str],
    *,
    out_stream: TextIO | BinaryIO,
    matcher: RuleMatcher,
    throttler: EventThrottler,
    player: AudioPlayer,
    hud: LiveHUD | None = None,
    anomaly_detector: AnomalyDetector | None = None,
    report: SessionReport | None = None,
    notifier: AlertNotifier | None = None,
    web_bridge: WebBridgeServer | None = None,
    coalesce_traces: bool = True,
    highlight: bool = False,
    hot_reload: bool = False,
    processor: _StreamProcessor | None = None,
) -> tuple[int, int]:
    """Execute ``command`` directly and sonify its combined stdout/stderr in real time."""
    proc = (
        processor
        if processor is not None
        else _StreamProcessor(
            out_stream=out_stream,
            matcher=matcher,
            throttler=throttler,
            player=player,
            hud=hud,
            anomaly_detector=anomaly_detector,
            report=report,
            notifier=notifier,
            web_bridge=web_bridge,
            coalesce_traces=coalesce_traces,
            highlight=highlight,
            hot_reload=hot_reload,
        )
    )
    child = subprocess.Popen(
        list(command),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )
    assert child.stdout is not None
    try:
        while True:
            raw_line = child.stdout.readline()
            if not raw_line:
                break
            proc.process_bytes(raw_line)
    finally:
        child.stdout.close()
        exit_code = child.wait()
        proc.finish()

    return exit_code, proc.lines_read


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Entry point for the ``log-sonifier`` CLI."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # Dedicated `log-sonifier init` subcommand for interactive TOML generation.
    if raw_argv and raw_argv[0] == "init":
        init_args = _build_init_parser().parse_args(raw_argv[1:])
        run_init_wizard(
            output_path=init_args.output,
            profile=init_args.profile,
            ignore_patterns=init_args.ignore,
            mute_normal=init_args.mute_normal,
            non_interactive=init_args.non_interactive,
            in_stream=in_stream,
            out_stream=out_stream,
        )
        return 0

    # Dedicated `log-sonifier check <config.toml>` validator subcommand.
    if raw_argv and raw_argv[0] == "check":
        check_args = _build_check_parser().parse_args(raw_argv[1:])
        return _run_check_config(
            check_args.config,
            out_stream=out_stream,
            err_stream=err_stream,
        )

    # Dedicated `log-sonifier demo` self-contained interactive showcase.
    demo_duration: float | None = None
    if raw_argv and raw_argv[0] == "demo":
        d_args = _build_demo_parser().parse_args(raw_argv[1:])
        demo_duration = d_args.duration
        synthesized_argv: list[str] = [
            "--no-auto-config",
            "--profile",
            d_args.profile,
            "--timbre",
            d_args.timbre,
            "--novelty",
            "--novelty-warmup",
            "10",
            "--recovery-quiet",
            "4.0",
            "--summary",
        ]
        if not d_args.no_drone:
            synthesized_argv.append("--drone")
        if d_args.no_tui:
            synthesized_argv.extend(["--hud", "--highlight", "--keys"])
        else:
            synthesized_argv.append("--tui")
            if not d_args.no_hold:
                synthesized_argv.append("--hold")
        if d_args.no_audio:
            synthesized_argv.append("--no-audio")
        if d_args.web is not None:
            synthesized_argv.extend(["--web", d_args.web])
        raw_argv = synthesized_argv

    cli_args, wrapped_cmd = _split_run_command(raw_argv)

    parser = build_parser()
    args = parser.parse_args(cli_args)

    if args.completions is not None:
        out_stream.write(generate_completions(args.completions))
        out_stream.flush()
        return 0

    if args.list_devices:
        return _emit_device_list(out_stream)

    if wrapped_cmd is not None and not wrapped_cmd:
        err_stream.write("[log-sonifier] Configuration error: 'run' requires a command.\n")
        err_stream.flush()
        return 2

    enable_metric_pitch = not args.no_metric_pitch
    parse_structured = not args.no_structured
    scale: ScaleName = (
        args.scale
        if args.scale is not None
        else ("pentatonic" if args.profile == "pentatonic" else "none")
    )

    rules_path: Path | None = args.rules
    if rules_path is None and not args.no_auto_config:
        rules_path = discover_config_path()

    try:
        if rules_path is not None:
            matcher = RuleMatcher.from_toml(
                rules_path,
                mute_normal=args.mute_normal,
                enable_metric_pitch=enable_metric_pitch,
                parse_structured=parse_structured,
                ignore_patterns=args.ignore,
            )
            profile_label = rules_path.stem
        else:
            matcher = RuleMatcher(
                profile=args.profile,
                mute_normal=args.mute_normal,
                enable_metric_pitch=enable_metric_pitch,
                parse_structured=parse_structured,
                ignore_patterns=args.ignore,
            )
            profile_label = args.profile

        throttler = EventThrottler(
            max_events_per_sec=args.rate_limit,
            recovery_quiet_s=args.recovery_quiet,
            tempo_boost=not args.no_tempo_boost,
        )
        anomaly_detector = (
            None if args.no_anomaly else AnomalyDetector(z_threshold=args.anomaly_z)
        )
        novelty_detector = (
            NoveltyDetector(warmup_lines=args.novelty_warmup) if args.novelty else None
        )
        notifier = (
            AlertNotifier(webhook_url=args.webhook, desktop=args.notify)
            if (args.webhook or args.notify)
            else None
        )
        active_proc_ref: list[_StreamProcessor] = []

        def _metrics_provider() -> dict[str, float]:
            if active_proc_ref:
                return active_proc_ref[0].metrics_snapshot()
            return {}

        web_bridge = (
            WebBridgeServer(args.web, metrics_provider=_metrics_provider)
            if args.web is not None
            else None
        )
        osc_sender = OSCSender(args.osc) if args.osc is not None else None
        report = SessionReport(profile=profile_label) if args.report is not None else None

        def _on_idle() -> None:
            if notifier is not None:
                notifier.notify(
                    "idle",
                    "log-sonifier idle alert",
                    f"No log activity received for {args.idle_alert}s.",
                    metadata={"idle_alert_s": args.idle_alert},
                )

        player = AudioPlayer(
            volume=args.volume,
            sample_rate=args.sample_rate,
            channels=1 if args.mono else 2,
            device=_parse_device_arg(args.device),
            scale=scale,
            timbre=args.timbre,
            reverb=args.reverb,
            drone=args.drone,
            ducking=not args.no_ducking,
            idle_alert_s=args.idle_alert,
            heartbeat_s=args.heartbeat,
            on_idle_alert=_on_idle if notifier is not None else None,
            record_path=args.record,
            enable_audio=not args.no_audio,
            err_stream=err_stream,
        )
    except (OSError, ValueError) as exc:
        err_stream.write(f"[log-sonifier] Configuration error: {exc}\n")
        err_stream.flush()
        return 2

    lines_read = 0
    exit_code = 0
    interrupted = False
    recorded_path: Path | None = None
    written_report: Path | None = None
    hud: LiveHUD | None = None
    tui: TuiConsole | None = None
    hotkeys: HotkeyListener | None = None

    player.start()
    if notifier is not None:
        notifier.start()
    if web_bridge is not None:
        web_url = web_bridge.start()
        err_stream.write(f"[log-sonifier] Web audio bridge listening at {web_url}\n")
        err_stream.flush()
    if osc_sender is not None:
        err_stream.write(
            f"[log-sonifier] OSC UDP output active -> {osc_sender.host}:{osc_sender.port}\n"
        )
        err_stream.flush()

    if args.tui and not args.test_sounds:
        if args.otlp is not None:
            wait_msg = (
                f"Listening for OpenTelemetry OTLP POST on http://{args.otlp}/v1/logs "
                "(send logs from another terminal or OTel Collector)..."
            )
        elif args.listen is not None:
            wait_msg = f"Listening on {args.listen} — waiting for incoming log packets..."
        elif args.follow:
            names = ", ".join(p.name for p in args.follow)
            wait_msg = f"Following {names} — waiting for new log lines..."
        else:
            wait_msg = "Waiting for log events..."
        tui = TuiConsole(
            err_stream,
            profile=profile_label,
            audio_mode=_audio_mode_label(player, web_bridge, osc_sender),
            scale=player.scale,
            timbre=player.timbre,
            volume=player.volume,
            drone_on=player.drone is not None,
            normal_muted=matcher.mute_normal,
            reverb=player.reverb,
            waiting_message=wait_msg,
        )
        tui.start()
    elif args.hud and not args.test_sounds:
        stdout_tty = bool(getattr(out_stream, "isatty", lambda: False)())
        hud = LiveHUD(
            err_stream,
            profile=profile_label,
            audio_mode=_audio_mode_label(player, web_bridge, osc_sender),
            stdout_is_tty=stdout_tty,
        )
        hud.start()

    coalesce_traces = not args.no_coalesce_traces
    processor = _StreamProcessor(
        out_stream=out_stream,
        matcher=matcher,
        throttler=throttler,
        player=player,
        hud=hud,
        tui=tui,
        anomaly_detector=anomaly_detector,
        novelty_detector=novelty_detector,
        report=report,
        notifier=notifier,
        web_bridge=web_bridge,
        osc_sender=osc_sender,
        coalesce_traces=coalesce_traces,
        highlight=args.highlight,
        hot_reload=args.hot_reload,
        explain=args.explain,
        err_stream=err_stream,
    )
    active_proc_ref.append(processor)

    if (args.keys or args.tui) and not args.test_sounds:
        def _toggle_normal() -> bool:
            matcher.mute_normal = not matcher.mute_normal
            return matcher.mute_normal

        def _play_test() -> None:
            ev = matcher.match("WARN hotkey sound check")
            if ev is not None:
                player.submit(ev)

        def _on_key(ch: str) -> None:
            action = handle_hotkey(
                ch,
                toggle_mute=player.toggle_mute,
                adjust_volume=player.adjust_volume,
                toggle_normal=_toggle_normal,
                play_test=_play_test,
                toggle_drone=player.toggle_drone,
                cycle_profile=matcher.cycle_profile,
                cycle_scale=player.cycle_scale,
                cycle_timbre=player.cycle_timbre,
                cycle_filter=tui.cycle_filter if tui is not None else None,
                toggle_pause=tui.toggle_pause if tui is not None else None,
                err_stream=err_stream,
            )
            if action is not None:
                processor.refresh_ui()

        hotkeys = HotkeyListener(_on_key)
        hotkeys.start()

    try:
        if demo_duration is not None:
            lines_read = run_demo_stream(
                processor.process_bytes,
                duration_s=demo_duration,
            )
            processor.finish()
        elif args.test_sounds:
            exit_code = _run_sound_preview(
                matcher=matcher,
                player=player,
                err_stream=err_stream,
                realtime=not args.no_audio,
            )
        elif args.replay is not None:
            lines_read = replay_log_file(
                args.replay,
                processor.process_bytes,
                speed=args.speed,
            )
            processor.finish()
        elif wrapped_cmd is not None:
            exit_code, lines_read = run_wrapped_command(
                wrapped_cmd,
                out_stream=out_stream,
                matcher=matcher,
                throttler=throttler,
                player=player,
                hud=hud,
                processor=processor,
            )
            if not args.no_exit_chime:
                chime = _build_exit_chime(exit_code)
                player.submit(chime)
                if web_bridge is not None:
                    web_bridge.publish(chime, line_preview=f"exit={exit_code}")
                if osc_sender is not None:
                    osc_sender.send_event(chime)
        elif args.otlp is not None:
            otlp_rx = OTLPReceiver(args.otlp, processor.process_bytes)
            err_stream.write(
                f"[log-sonifier] OpenTelemetry OTLP/HTTP receiver listening at "
                f"http://{otlp_rx.host}:{otlp_rx.requested_port}/v1/logs\n"
            )
            err_stream.flush()
            try:
                otlp_rx.serve_forever()
            finally:
                otlp_rx.stop()
                processor.finish()
                lines_read = processor.lines_read
        elif args.listen is not None:
            listener = NetworkListener(args.listen, processor.process_bytes)
            err_stream.write(
                f"[log-sonifier] Listening on "
                f"{listener.proto}://{listener.host}:{listener.requested_port}\n"
            )
            err_stream.flush()
            try:
                listener.serve_forever()
            finally:
                listener.stop()
                processor.finish()
                lines_read = processor.lines_read
        elif args.follow:
            lines_read = follow_files(
                args.follow,
                out_stream=out_stream,
                matcher=matcher,
                throttler=throttler,
                player=player,
                hud=hud,
                from_start=args.from_start,
                prefix_source=args.prefix_source,
                processor=processor,
            )
        else:
            lines_read = stream_logs(
                in_stream=in_stream,
                out_stream=out_stream,
                matcher=matcher,
                throttler=throttler,
                player=player,
                hud=hud,
                processor=processor,
            )
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if hotkeys is not None:
            hotkeys.stop()
        if tui is not None and args.hold and not interrupted:
            processor.refresh_ui(
                status_banner=f"Stream finished (exit={exit_code}) — press any key to close"
            )
            tui.wait_for_dismiss()
        if tui is not None:
            tui.stop()
        if hud is not None:
            hud.stop()
        if web_bridge is not None:
            web_bridge.stop()
        if osc_sender is not None:
            osc_sender.close()
        if notifier is not None:
            notifier.stop()
        recorded_path = player.stop(drain=not interrupted)

    if report is not None and args.report is not None:
        written_report = report.write(
            args.report,
            lines_read=lines_read,
            stats=throttler.stats,
            played_events=player.synthesized_events,
            idle_alerts=player.idle_alerts_emitted,
        )

    if (args.summary or args.tui) and not args.test_sounds:
        _render_summary(
            err_stream,
            lines_read,
            throttler,
            player,
            recorded_path,
            anomalies=anomaly_detector.anomalies_detected if anomaly_detector is not None else 0,
            novelties=novelty_detector.novelties_detected if novelty_detector is not None else 0,
            report_path=written_report,
        )

    return 130 if interrupted else exit_code


if __name__ == "__main__":
    raise SystemExit(main())
