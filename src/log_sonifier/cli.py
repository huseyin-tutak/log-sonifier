"""Command-line interface, pass-through streamer, file follower, and command wrapper."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import BinaryIO, TextIO

from log_sonifier import __version__
from log_sonifier.hotkeys import HotkeyListener, handle_hotkey
from log_sonifier.hud import LiveHUD, highlight_line_bytes
from log_sonifier.player import AudioPlayer, list_audio_devices
from log_sonifier.rules import (
    PRIORITY_INCIDENT,
    VALID_PROFILES,
    RuleMatcher,
    SoundEvent,
    discover_config_path,
)
from log_sonifier.synth import DEFAULT_SAMPLE_RATE, VALID_SCALES, ScaleName
from log_sonifier.throttle import EventThrottler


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
            "Read streaming log lines from stdin, a followed file, or a wrapped command, "
            "pass them through to stdout, and synthesize procedural ambient audio cues."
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
        "--reverb",
        type=float,
        default=0.2,
        help="Ambient reverb/echo wet level in [0.0, 1.0] (default: 0.2).",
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
        "--idle-alert",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Play a gentle chime if no log lines arrive for SECONDS (dead-man's switch).",
    )
    parser.add_argument(
        "-f",
        "--follow",
        type=Path,
        default=None,
        metavar="FILE",
        help="Tail a log file in real time (tail -f style with rotation support).",
    )
    parser.add_argument(
        "--from-start",
        action="store_true",
        help="When using --follow, read existing file content from the beginning.",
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
        help="Disable live speaker playback (useful with --record or in headless CI).",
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
        "--highlight",
        action="store_true",
        help="Colorize WARN/ERROR lines with ANSI codes when stdout is an interactive TTY.",
    )
    parser.add_argument(
        "--keys",
        action="store_true",
        help="Enable live keyboard shortcuts (m=mute, +/-=volume, n=normal, t=test).",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a concise session summary to stderr when the stream closes.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _split_run_command(argv: Sequence[str]) -> tuple[list[str], list[str] | None]:
    """Split ``log-sonifier [flags] run [--] <cmd...>`` into CLI flags and wrapped command."""
    args = list(argv)
    if "run" not in args:
        return args, None

    # Only treat 'run' as the subcommand when it is not an argument value of a preceding option.
    options_with_value = {
        "--profile",
        "--rules",
        "--ignore",
        "--volume",
        "--rate-limit",
        "--scale",
        "--reverb",
        "--device",
        "--idle-alert",
        "-f",
        "--follow",
        "--record",
        "--sample-rate",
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
        i += 1
    return args, None


def _render_summary(
    err_stream: TextIO,
    lines_read: int,
    throttler: EventThrottler,
    player: AudioPlayer,
    recorded_path: Path | None,
) -> None:
    stats = throttler.stats
    summary = (
        f"[log-sonifier] lines={lines_read} matched={stats.total_seen} "
        f"played={player.synthesized_events} throttled={stats.total_dropped} "
        f"warns={stats.warn_seen} errors={stats.error_seen}"
    )
    if stats.incident_emitted > 0:
        summary += f" incidents={stats.incident_emitted}"
    if recorded_path is not None:
        summary += f" wav={recorded_path}"

    try:
        from rich.console import Console

        Console(file=err_stream, highlight=False, markup=False).print(
            summary, style="dim cyan"
        )
    except Exception:
        err_stream.write(summary + "\n")
        err_stream.flush()


def _audio_mode_label(player: AudioPlayer) -> str:
    if player.audio_available and player.record_path is not None:
        return "LIVE+REC"
    if player.audio_available:
        return "LIVE"
    if player.record_path is not None:
        return "REC"
    return "SILENT"


def _emit_device_list(out_stream: TextIO) -> int:
    devices = list_audio_devices()
    if not devices:
        out_stream.write("No output audio devices found.\n")
        out_stream.flush()
        return 0
    for dev in devices:
        marker = "*" if dev["is_default"] else " "
        out_stream.write(
            f"{marker} [{dev['id']}] {dev['name']} "
            f"(ch={dev['channels']}, sr={int(dev['default_samplerate'])}Hz)\n"  # type: ignore[arg-type]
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
            "incident (error storm)",
            SoundEvent(
                kind="incident",
                pitch_hz=110.0,
                chord_pitches_hz=(130.81, 164.81, 220.0),
                duration_ms=340.0,
                gain=0.55,
                waveform="triangle",
                priority=PRIORITY_INCIDENT,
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
            time.sleep(max(0.28, (event.duration_ms / 1000.0) + 0.14))
    return 0


class _StreamProcessor:
    """Shared line-processing core used by stdin, --follow, and `run` modes."""

    def __init__(
        self,
        *,
        out_stream: TextIO | BinaryIO,
        matcher: RuleMatcher,
        throttler: EventThrottler,
        player: AudioPlayer,
        hud: LiveHUD | None = None,
        highlight: bool = False,
        hot_reload: bool = False,
    ) -> None:
        self._out_stream = out_stream
        self._out_buf = getattr(out_stream, "buffer", None)
        self._matcher = matcher
        self._throttler = throttler
        self._player = player
        self._hud = hud
        stdout_tty = bool(getattr(out_stream, "isatty", lambda: False)())
        self._highlight = highlight and stdout_tty
        self._hot_reload = hot_reload
        self._last_reload_check = time.monotonic()
        self.lines_read: int = 0
        self.last_metric_ms: float | None = None

    def _maybe_reload_rules(self) -> None:
        if not self._hot_reload:
            return
        now = time.monotonic()
        if (now - self._last_reload_check) >= 1.0:
            self._last_reload_check = now
            self._matcher.reload_if_changed()

    def process_bytes(self, raw_line: bytes) -> None:
        self.lines_read += 1
        self._maybe_reload_rules()
        self._player.notify_activity()

        text_line = raw_line.decode("utf-8", errors="replace")
        event = self._matcher.match(text_line)
        kind: str | None = event.kind if event is not None else None

        if self._hud is not None:
            self._hud.clear_line()

        to_write = highlight_line_bytes(raw_line, kind) if self._highlight else raw_line
        if self._out_buf is not None:
            self._out_buf.write(to_write)
            self._out_buf.flush()
        else:
            decoded_out = to_write.decode("utf-8", errors="replace")
            self._out_stream.write(decoded_out)  # type: ignore[arg-type]
            self._out_stream.flush()

        if event is not None:
            if event.metric_value is not None:
                self.last_metric_ms = event.metric_value
            permitted = self._throttler.process(event)
            if permitted is not None:
                self._player.submit(permitted)

        self._update_hud(force=False)

    def process_text(self, line: str) -> None:
        self.lines_read += 1
        self._maybe_reload_rules()
        self._player.notify_activity()

        event = self._matcher.match(line)
        kind: str | None = event.kind if event is not None else None

        if self._hud is not None:
            self._hud.clear_line()

        if self._highlight and kind is not None:
            highlighted = highlight_line_bytes(line.encode("utf-8"), kind).decode("utf-8")
            self._out_stream.write(highlighted)  # type: ignore[arg-type]
        else:
            self._out_stream.write(line)  # type: ignore[arg-type]
        self._out_stream.flush()

        if event is not None:
            if event.metric_value is not None:
                self.last_metric_ms = event.metric_value
            permitted = self._throttler.process(event)
            if permitted is not None:
                self._player.submit(permitted)

        self._update_hud(force=False)

    def _update_hud(self, *, force: bool) -> None:
        if self._hud is None:
            return
        self._hud.update(
            lines_read=self.lines_read,
            rate_lps=self._throttler.current_rate_lps,
            stats=self._throttler.stats,
            played_events=self._player.synthesized_events,
            last_metric_ms=self.last_metric_ms,
            history=self._throttler.rate_history(10),
            muted=self._player.muted,
            volume=self._player.volume,
            force=force,
        )

    def finish(self) -> None:
        self._update_hud(force=True)


def stream_logs(
    *,
    in_stream: TextIO | BinaryIO,
    out_stream: TextIO | BinaryIO,
    matcher: RuleMatcher,
    throttler: EventThrottler,
    player: AudioPlayer,
    hud: LiveHUD | None = None,
    highlight: bool = False,
    hot_reload: bool = False,
) -> int:
    """Pass every line from ``in_stream`` to ``out_stream`` unchanged while sonifying events."""
    proc = _StreamProcessor(
        out_stream=out_stream,
        matcher=matcher,
        throttler=throttler,
        player=player,
        hud=hud,
        highlight=highlight,
        hot_reload=hot_reload,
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
    """Follow a growing log file (``tail -f`` style) with truncation/rotation handling."""
    proc = _StreamProcessor(
        out_stream=out_stream,
        matcher=matcher,
        throttler=throttler,
        player=player,
        hud=hud,
        highlight=highlight,
        hot_reload=hot_reload,
    )

    while not path.exists():
        if stop_predicate is not None and stop_predicate():
            return proc.lines_read
        time.sleep(poll_interval_s)

    fh = path.open("rb")
    try:
        st = os.fstat(fh.fileno())
        file_id = (st.st_dev, st.st_ino)
        if not from_start:
            fh.seek(0, os.SEEK_END)

        while True:
            if stop_predicate is not None and stop_predicate():
                break

            raw_line = fh.readline()
            if raw_line:
                proc.process_bytes(raw_line)
                continue

            # Detect log rotation or truncation when at EOF.
            try:
                cur_st = path.stat()
                cur_id = (cur_st.st_dev, cur_st.st_ino)
                if cur_id != file_id:
                    fh.close()
                    fh = path.open("rb")
                    file_id = cur_id
                    continue
                if cur_st.st_size < fh.tell():
                    fh.seek(0)
                    continue
            except OSError:
                pass

            time.sleep(poll_interval_s)
    finally:
        fh.close()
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
    highlight: bool = False,
    hot_reload: bool = False,
) -> tuple[int, int]:
    """Execute ``command`` directly and sonify its combined stdout/stderr in real time.

    Returns ``(exit_code, lines_read)``.
    """
    proc = _StreamProcessor(
        out_stream=out_stream,
        matcher=matcher,
        throttler=throttler,
        player=player,
        hud=hud,
        highlight=highlight,
        hot_reload=hot_reload,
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
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    cli_args, wrapped_cmd = _split_run_command(raw_argv)

    parser = build_parser()
    args = parser.parse_args(cli_args)

    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr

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
            tempo_boost=not args.no_tempo_boost,
        )
        player = AudioPlayer(
            volume=args.volume,
            sample_rate=args.sample_rate,
            channels=1 if args.mono else 2,
            device=_parse_device_arg(args.device),
            scale=scale,
            reverb=args.reverb,
            idle_alert_s=args.idle_alert,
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
    hud: LiveHUD | None = None
    hotkeys: HotkeyListener | None = None

    player.start()
    if args.hud and not args.test_sounds:
        stdout_tty = bool(getattr(out_stream, "isatty", lambda: False)())
        hud = LiveHUD(
            err_stream,
            profile=profile_label,
            audio_mode=_audio_mode_label(player),
            stdout_is_tty=stdout_tty,
        )
        hud.start()

    if args.keys and not args.test_sounds:
        def _toggle_normal() -> bool:
            matcher.mute_normal = not matcher.mute_normal
            return matcher.mute_normal

        def _play_test() -> None:
            ev = matcher.match("WARN hotkey sound check")
            if ev is not None:
                player.submit(ev)

        hotkeys = HotkeyListener(
            lambda ch: handle_hotkey(
                ch,
                toggle_mute=player.toggle_mute,
                adjust_volume=player.adjust_volume,
                toggle_normal=_toggle_normal,
                play_test=_play_test,
                err_stream=err_stream,
            )
        )
        hotkeys.start()

    try:
        if args.test_sounds:
            exit_code = _run_sound_preview(
                matcher=matcher,
                player=player,
                err_stream=err_stream,
                realtime=not args.no_audio,
            )
        elif wrapped_cmd is not None:
            exit_code, lines_read = run_wrapped_command(
                wrapped_cmd,
                out_stream=out_stream,
                matcher=matcher,
                throttler=throttler,
                player=player,
                hud=hud,
                highlight=args.highlight,
                hot_reload=args.hot_reload,
            )
        elif args.follow is not None:
            lines_read = follow_file(
                args.follow,
                out_stream=out_stream,
                matcher=matcher,
                throttler=throttler,
                player=player,
                hud=hud,
                from_start=args.from_start,
                highlight=args.highlight,
                hot_reload=args.hot_reload,
            )
        else:
            lines_read = stream_logs(
                in_stream=in_stream,
                out_stream=out_stream,
                matcher=matcher,
                throttler=throttler,
                player=player,
                hud=hud,
                highlight=args.highlight,
                hot_reload=args.hot_reload,
            )
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if hotkeys is not None:
            hotkeys.stop()
        if hud is not None:
            hud.stop()
        recorded_path = player.stop(drain=not interrupted)

    if args.summary and not args.test_sounds:
        _render_summary(err_stream, lines_read, throttler, player, recorded_path)

    return 130 if interrupted else exit_code


if __name__ == "__main__":
    raise SystemExit(main())
