"""Command-line interface and pass-through stdin->stdout log stream processor."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO, TextIO

from log_sonifier import __version__
from log_sonifier.hud import LiveHUD
from log_sonifier.player import AudioPlayer
from log_sonifier.rules import RuleMatcher
from log_sonifier.synth import DEFAULT_SAMPLE_RATE
from log_sonifier.throttle import EventThrottler


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``log-sonifier`` CLI."""
    parser = argparse.ArgumentParser(
        prog="log-sonifier",
        description=(
            "Read streaming log lines from stdin, pass them through unchanged to stdout, "
            "and synthesize unobtrusive procedural ambient audio cues."
        ),
    )
    parser.add_argument(
        "--profile",
        choices=("ambient", "minimal"),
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
        "--record",
        type=Path,
        default=None,
        help="Export synthesized audio timeline to a 16-bit PCM WAV file.",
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
        help="Show a live Rich status bar (events/min, error rate) on stderr.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print a concise session summary to stderr when stdin closes.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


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


def stream_logs(
    *,
    in_stream: TextIO | BinaryIO,
    out_stream: TextIO | BinaryIO,
    matcher: RuleMatcher,
    throttler: EventThrottler,
    player: AudioPlayer,
    hud: LiveHUD | None = None,
) -> int:
    """Pass every line from ``in_stream`` to ``out_stream`` unchanged while sonifying events.

    If binary buffers are available, bytes are forwarded verbatim and decoded with
    ``errors="replace"`` for regex matching so invalid UTF-8 never interrupts pass-through.
    """
    lines_read = 0
    last_metric_ms: float | None = None
    in_buf = getattr(in_stream, "buffer", None)
    out_buf = getattr(out_stream, "buffer", None)

    def _process_text_line(text_line: str) -> None:
        nonlocal last_metric_ms
        event = matcher.match(text_line)
        if event is not None:
            if event.metric_value is not None:
                last_metric_ms = event.metric_value
            permitted = throttler.process(event)
            if permitted is not None:
                player.submit(permitted)
        if hud is not None:
            hud.update(
                lines_read=lines_read,
                rate_lps=throttler.current_rate_lps,
                stats=throttler.stats,
                played_events=player.synthesized_events,
                last_metric_ms=last_metric_ms,
            )

    if in_buf is not None and out_buf is not None:
        while True:
            raw_line = in_buf.readline()
            if not raw_line:
                break
            lines_read += 1
            if hud is not None:
                hud.clear_line()
            out_buf.write(raw_line)
            out_buf.flush()
            _process_text_line(raw_line.decode("utf-8", errors="replace"))
    else:
        for line in in_stream:
            lines_read += 1
            if hud is not None:
                hud.clear_line()
            out_stream.write(line)  # type: ignore[arg-type]
            out_stream.flush()
            text_line = (
                line.decode("utf-8", errors="replace")
                if isinstance(line, bytes)
                else line
            )
            _process_text_line(text_line)

    if hud is not None:
        hud.update(
            lines_read=lines_read,
            rate_lps=throttler.current_rate_lps,
            stats=throttler.stats,
            played_events=player.synthesized_events,
            last_metric_ms=last_metric_ms,
            force=True,
        )

    return lines_read


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Entry point for the ``log-sonifier`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    enable_metric_pitch = not args.no_metric_pitch

    try:
        if args.rules is not None:
            matcher = RuleMatcher.from_toml(
                args.rules,
                mute_normal=args.mute_normal,
                enable_metric_pitch=enable_metric_pitch,
            )
            profile_label = args.rules.stem
        else:
            matcher = RuleMatcher(
                profile=args.profile,
                mute_normal=args.mute_normal,
                enable_metric_pitch=enable_metric_pitch,
            )
            profile_label = args.profile

        throttler = EventThrottler(
            max_events_per_sec=args.rate_limit,
            tempo_boost=not args.no_tempo_boost,
        )
        player = AudioPlayer(
            volume=args.volume,
            sample_rate=args.sample_rate,
            record_path=args.record,
            enable_audio=not args.no_audio,
            err_stream=err_stream,
        )
    except (OSError, ValueError) as exc:
        err_stream.write(f"[log-sonifier] Configuration error: {exc}\n")
        err_stream.flush()
        return 2

    lines_read = 0
    interrupted = False
    recorded_path: Path | None = None
    hud: LiveHUD | None = None

    player.start()
    if args.hud:
        stdout_tty = bool(getattr(out_stream, "isatty", lambda: False)())
        hud = LiveHUD(
            err_stream,
            profile=profile_label,
            audio_mode=_audio_mode_label(player),
            stdout_is_tty=stdout_tty,
        )
        hud.start()

    try:
        lines_read = stream_logs(
            in_stream=in_stream,
            out_stream=out_stream,
            matcher=matcher,
            throttler=throttler,
            player=player,
            hud=hud,
        )
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if hud is not None:
            hud.stop()
        recorded_path = player.stop(drain=not interrupted)

    if args.summary:
        _render_summary(err_stream, lines_read, throttler, player, recorded_path)

    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
