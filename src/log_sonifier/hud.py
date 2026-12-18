"""Optional live terminal status bar rendered strictly to stderr using Rich."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TextIO

from rich.console import Console
from rich.live import Live
from rich.text import Text

from log_sonifier.throttle import ThrottleStats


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


def build_status_text(snapshot: HudSnapshot) -> Text:
    """Format a compact, single-line Rich :class:`Text` status bar."""
    text = Text()
    text.append(" log-sonifier ", style="bold black on cyan")
    text.append(f" [{snapshot.profile}|{snapshot.audio_mode}] ", style="dim")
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
    return text


class LiveHUD:
    """Rate-limited Rich live status display attached exclusively to ``stderr``.

    Never writes to ``stdout``, preserving clean pass-through piping.
    """

    def __init__(
        self,
        err_stream: TextIO,
        *,
        profile: str,
        audio_mode: str,
        refresh_interval_s: float = 0.2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._profile = profile
        self._audio_mode = audio_mode
        self._refresh_interval_s = max(0.05, float(refresh_interval_s))
        self._clock = clock
        self._last_refresh: float = 0.0
        self._console = Console(file=err_stream, highlight=False, markup=False)
        self._live: Live | None = None

    def start(self) -> None:
        """Start the live status bar on stderr."""
        if self._live is not None:
            return
        initial = build_status_text(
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
        self._live = Live(
            initial,
            console=self._console,
            auto_refresh=False,
            transient=True,
        )
        self._live.start(refresh=True)
        self._last_refresh = self._clock()

    def update(
        self,
        *,
        lines_read: int,
        rate_lps: float,
        stats: ThrottleStats,
        played_events: int,
        last_metric_ms: float | None = None,
        force: bool = False,
    ) -> None:
        """Refresh the HUD if enough time has elapsed since the previous draw."""
        if self._live is None:
            return
        now = self._clock()
        if not force and (now - self._last_refresh) < self._refresh_interval_s:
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
        )
        self._live.update(build_status_text(snapshot), refresh=True)

    def stop(self) -> None:
        """Stop and clear the transient live bar."""
        if self._live is not None:
            self._live.stop()
            self._live = None
