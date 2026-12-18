"""Optional live terminal status bar (with sparkline) and optional ANSI highlighting."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TextIO

from rich.console import Console
from rich.control import Control
from rich.segment import ControlType
from rich.text import Text

from log_sonifier.throttle import ThrottleStats

_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"

_ANSI_RESET = b"\x1b[0m"
_KIND_ANSI_PREFIX: dict[str, bytes] = {
    "incident": b"\x1b[1;91m",
    "error": b"\x1b[31m",
    "warn": b"\x1b[33m",
    "success": b"\x1b[32m",
}


def render_sparkline(values: Sequence[int]) -> str:
    """Render a sequence of non-negative counts as a compact Unicode sparkline."""
    if not values:
        return ""
    peak = max(values)
    if peak <= 0:
        return _SPARK_BLOCKS[0] * len(values)
    last_idx = len(_SPARK_BLOCKS) - 1
    return "".join(
        _SPARK_BLOCKS[min(last_idx, int(round((max(0, v) / peak) * last_idx)))]
        for v in values
    )


def highlight_line_bytes(raw_line: bytes, kind: str | None) -> bytes:
    """Wrap a single log line in ANSI color codes while preserving trailing line endings."""
    if kind is None or kind not in _KIND_ANSI_PREFIX:
        return raw_line
    prefix = _KIND_ANSI_PREFIX[kind]
    if raw_line.endswith(b"\r\n"):
        return prefix + raw_line[:-2] + _ANSI_RESET + b"\r\n"
    if raw_line.endswith(b"\n"):
        return prefix + raw_line[:-1] + _ANSI_RESET + b"\n"
    return prefix + raw_line + _ANSI_RESET


@dataclass(frozen=True, slots=True)
class HudSnapshot:
    """Point-in-time metrics rendered in the live stderr status bar."""

    lines_read: int
    events_per_min: float
    error_rate_pct: float
    stats: ThrottleStats
    played_events: int
    audio_mode: str
    profile: str
    last_metric_ms: float | None = None
    history: tuple[int, ...] = ()
    muted: bool = False
    volume: float | None = None


def build_status_text(snapshot: HudSnapshot) -> Text:
    """Format a compact, single-line Rich :class:`Text` status bar."""
    text = Text(no_wrap=True, overflow="ellipsis")
    text.append(" log-sonifier ", style="bold black on cyan")
    mode = "MUTED" if snapshot.muted else snapshot.audio_mode
    text.append(f" [{snapshot.profile}|{mode}] ", style="bold yellow" if snapshot.muted else "dim")
    if snapshot.history:
        text.append(render_sparkline(snapshot.history) + " ", style="bright_cyan")
    text.append(f"lines:{snapshot.lines_read} ", style="white")
    text.append(f"rate:{snapshot.events_per_min:.0f}/min ", style="cyan")
    text.append(f"played:{snapshot.played_events} ", style="green")
    text.append(f"drop:{snapshot.stats.total_dropped} ", style="dim")

    warn_style = "bold yellow" if snapshot.stats.warn_seen > 0 else "dim"
    err_style = "bold red" if snapshot.stats.error_seen > 0 else "dim"
    text.append(f"warn:{snapshot.stats.warn_seen} ", style=warn_style)
    text.append(
        f"err:{snapshot.stats.error_seen} ({snapshot.error_rate_pct:.1f}%)",
        style=err_style,
    )
    if snapshot.last_metric_ms is not None:
        text.append(f"  metric:{snapshot.last_metric_ms:.0f}ms", style="magenta")
    if snapshot.volume is not None:
        text.append(f"  vol:{snapshot.volume:.1f}", style="dim")
    return text


def _is_tty(stream: object) -> bool:
    isatty = getattr(stream, "isatty", None)
    if callable(isatty):
        try:
            return bool(isatty())
        except Exception:
            return False
    return False


class LiveHUD:
    """Single-line Rich status bar pinned cleanly to the bottom of ``stderr``.

    When ``stdout`` and ``stderr`` share an interactive terminal, calling
    :meth:`clear_line` immediately before each ``stdout`` log write ensures the HUD
    never interleaves or glues onto pass-through log lines.
    """

    def __init__(
        self,
        err_stream: TextIO,
        *,
        profile: str,
        audio_mode: str,
        stdout_is_tty: bool = True,
        refresh_interval_s: float = 0.15,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._profile = profile
        self._audio_mode = audio_mode
        self._err_stream = err_stream
        self._err_is_tty = _is_tty(err_stream)
        self._share_tty = self._err_is_tty and stdout_is_tty
        self._refresh_interval_s = max(0.05, float(refresh_interval_s))
        self._clock = clock
        self._last_refresh: float = 0.0
        self._visible: bool = False
        self._active: bool = False
        self._console = Console(
            file=err_stream,
            highlight=False,
            markup=False,
            soft_wrap=False,
        )

    def _erase_current_line(self) -> None:
        if self._err_is_tty:
            self._console.control(
                Control(ControlType.CARRIAGE_RETURN, (ControlType.ERASE_IN_LINE, 2))
            )
            self._err_stream.flush()
        self._visible = False

    def _draw(self, snapshot: HudSnapshot) -> None:
        text = build_status_text(snapshot)
        if self._err_is_tty:
            max_width = max(20, self._console.width - 1)
            text.truncate(max_width, overflow="ellipsis")
            self._console.control(
                Control(ControlType.CARRIAGE_RETURN, (ControlType.ERASE_IN_LINE, 2))
            )
            self._console.print(text, end="", overflow="ellipsis", crop=True)
            self._err_stream.flush()
            self._visible = True
        else:
            self._console.print(text, overflow="ellipsis", crop=True)
            self._err_stream.flush()
            self._visible = False

    def start(self) -> None:
        """Activate the live status bar on stderr."""
        if self._active:
            return
        self._active = True
        self._last_refresh = self._clock()
        self._draw(
            HudSnapshot(
                lines_read=0,
                events_per_min=0.0,
                error_rate_pct=0.0,
                stats=ThrottleStats(),
                played_events=0,
                audio_mode=self._audio_mode,
                profile=self._profile,
            )
        )

    def clear_line(self) -> None:
        """Erase the pinned status bar before a pass-through line is written to stdout."""
        if self._active and self._visible and self._share_tty:
            self._erase_current_line()

    def update(
        self,
        *,
        lines_read: int,
        rate_lps: float,
        stats: ThrottleStats,
        played_events: int,
        last_metric_ms: float | None = None,
        history: Sequence[int] = (),
        muted: bool = False,
        volume: float | None = None,
        profile: str | None = None,
        audio_mode: str | None = None,
        force: bool = False,
    ) -> None:
        """Redraw the status bar cleanly on the bottom line."""
        if not self._active:
            return
        if profile is not None:
            self._profile = profile
        if audio_mode is not None:
            self._audio_mode = audio_mode

        now = self._clock()
        needs_repin = self._share_tty and not self._visible and rate_lps < 15.0
        if not force and not needs_repin and (now - self._last_refresh) < self._refresh_interval_s:
            return

        self._last_refresh = now
        error_rate_pct = (
            (stats.error_seen / lines_read) * 100.0 if lines_read > 0 else 0.0
        )
        snapshot = HudSnapshot(
            lines_read=lines_read,
            events_per_min=rate_lps * 60.0,
            error_rate_pct=error_rate_pct,
            stats=stats,
            played_events=played_events,
            audio_mode=self._audio_mode,
            profile=self._profile,
            last_metric_ms=last_metric_ms,
            history=tuple(history),
            muted=muted,
            volume=volume,
        )
        self._draw(snapshot)

    def stop(self) -> None:
        """Erase the transient status bar and deactivate the HUD."""
        if not self._active:
            return
        if self._visible:
            self._erase_current_line()
        self._active = False
