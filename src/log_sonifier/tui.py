"""Full-screen interactive Rich TUI acoustic mixer and live log monitor (--tui)."""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TextIO

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from log_sonifier import __version__
from log_sonifier.hud import render_sparkline
from log_sonifier.throttle import ThrottleStats

_KIND_STYLES: dict[str, str] = {
    "incident": "bold bright_red",
    "error": "red",
    "warn": "yellow",
    "anomaly": "magenta",
    "novelty": "bright_magenta",
    "recovery": "bold bright_green",
    "success": "green",
    "idle": "cyan",
    "heartbeat": "dim cyan",
    "normal": "white",
}

_FILTER_MODES: tuple[str, ...] = ("all", "warn+", "error")
_WARN_PLUS_KINDS: frozenset[str] = frozenset(
    {"warn", "error", "incident", "anomaly", "novelty", "recovery"}
)
_ERROR_ONLY_KINDS: frozenset[str] = frozenset({"error", "incident"})


def render_level_bar(ratio: float, *, width: int = 12) -> str:
    """Render a crisp Unicode bar gauge for a ratio in ``[0.0, 1.0]``."""
    clamped = min(1.0, max(0.0, float(ratio)))
    filled = int(round(clamped * width))
    return ("━" * filled) + ("─" * (width - filled))


def render_pan_meter(pan: float, *, width: int = 11) -> str:
    """Render a stereo pan position indicator ``[L ────●──── R]`` for ``pan`` in ``[-1, 1]``."""
    clamped = min(1.0, max(-1.0, float(pan)))
    idx = int(round(((clamped + 1.0) * 0.5) * (width - 1)))
    chars = ["─"] * width
    chars[idx] = "●"
    return f"L {''.join(chars)} R"


@dataclass(frozen=True, slots=True)
class TuiSnapshot:
    """Immutable view model rendered by :func:`build_tui_layout`."""

    profile: str
    audio_mode: str
    scale: str
    volume: float
    muted: bool
    drone_on: bool
    drone_tension: float
    normal_muted: bool
    reverb: float
    lines_read: int
    rate_lps: float
    stats: ThrottleStats
    played_events: int
    timbre: str = "synth"
    vu_left: float = 0.0
    vu_right: float = 0.0
    filter_mode: str = "all"
    paused: bool = False
    anomalies: int = 0
    last_metric_ms: float | None = None
    last_pitch_hz: float | None = None
    last_pan: float = 0.0
    last_kind: str | None = None
    history: tuple[int, ...] = ()
    recent_lines: tuple[tuple[str | None, float | None, str], ...] = ()
    status_banner: str | None = None
    waiting_message: str = "Waiting for log events..."


def build_tui_layout(snapshot: TuiSnapshot) -> Layout:
    """Build the full-screen Rich :class:`Layout` for ``log-sonifier --tui``."""
    layout = Layout(name="root")
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body", ratio=1),
        Layout(name="footer", size=3),
    )
    layout["body"].split_row(
        Layout(name="mixer", ratio=2, minimum_size=36),
        Layout(name="logs", ratio=3, minimum_size=40),
    )

    # --- Header ---
    header_text = Text(no_wrap=True, overflow="ellipsis")
    header_text.append(f" log-sonifier v{__version__} ", style="bold black on cyan")
    mode = "MUTED" if snapshot.muted else snapshot.audio_mode
    header_text.append(
        f"  [{snapshot.profile} | {mode}]",
        style="bold yellow" if snapshot.muted else "bold cyan",
    )
    if snapshot.history:
        header_text.append(f"   {render_sparkline(snapshot.history)}", style="bright_cyan")
    vol_ratio = 0.0 if snapshot.muted else min(1.0, snapshot.volume / 1.5)
    vol_pct = int(round(snapshot.volume * 100))
    header_text.append(f"   VOL {render_level_bar(vol_ratio, width=10)} {vol_pct}%", style="green")
    layout["header"].update(Panel(header_text, border_style="cyan"))

    # --- Left panel: Acoustic Mixer & Live Telemetry ---
    mixer_table = Table.grid(expand=True, padding=(0, 1))
    mixer_table.add_column(style="dim", width=15)
    mixer_table.add_column(justify="left")

    mixer_table.add_row("Profile", Text(snapshot.profile, style="bold cyan"))
    mixer_table.add_row(
        "Timbre / Scale", Text(f"{snapshot.timbre} / {snapshot.scale}", style="white")
    )
    mixer_table.add_row(
        "Normal Clicks",
        Text("MUTED", style="yellow") if snapshot.normal_muted else Text("ACTIVE", style="green"),
    )
    tension_pct = int(round(snapshot.drone_tension * 100))
    drone_text = (
        Text(
            f"ON  {render_level_bar(snapshot.drone_tension, width=8)} {tension_pct}%",
            style="bright_magenta",
        )
        if snapshot.drone_on
        else Text("OFF", style="dim")
    )
    mixer_table.add_row("Ambient Drone", drone_text)
    mixer_table.add_row("Reverb Wet", Text(f"{int(round(snapshot.reverb * 100))}%", style="white"))

    err_pct = (
        (snapshot.stats.error_seen / snapshot.lines_read) * 100.0
        if snapshot.lines_read > 0
        else 0.0
    )
    mixer_table.add_row(
        "Lines / Rate",
        Text(f"{snapshot.lines_read:,}  ({snapshot.rate_lps * 60.0:.0f}/min)", style="cyan"),
    )
    mixer_table.add_row(
        "Played / Drop",
        Text(f"{snapshot.played_events} / {snapshot.stats.total_dropped}", style="green"),
    )
    warn_style = "bold yellow" if snapshot.stats.warn_seen else "dim"
    mixer_table.add_row("Warnings", Text(str(snapshot.stats.warn_seen), style=warn_style))
    mixer_table.add_row(
        "Errors",
        Text(
            f"{snapshot.stats.error_seen} ({err_pct:.1f}%)",
            style="bold red" if snapshot.stats.error_seen else "dim",
        ),
    )
    inc_anom = f"{snapshot.stats.incident_emitted} / {snapshot.anomalies}"
    has_alert = bool(snapshot.stats.incident_emitted or snapshot.anomalies)
    inc_style = "bold bright_red" if has_alert else "dim"
    mixer_table.add_row("Inc / Anom", Text(inc_anom, style=inc_style))
    if snapshot.last_metric_ms is not None:
        mixer_table.add_row(
            "Last Latency", Text(f"{snapshot.last_metric_ms:.0f} ms", style="magenta")
        )

    pitch_label = f"{snapshot.last_pitch_hz:.0f} Hz" if snapshot.last_pitch_hz else "—"
    kind_style = _KIND_STYLES.get(snapshot.last_kind or "normal", "white")
    mixer_table.add_row("Last Pitch", Text(pitch_label, style=kind_style))
    mixer_table.add_row(
        "Stereo Pan", Text(render_pan_meter(snapshot.last_pan), style="bright_cyan")
    )
    vu_l_style = "red" if snapshot.vu_left > 0.8 else "bright_green"
    vu_r_style = "red" if snapshot.vu_right > 0.8 else "bright_green"
    mixer_table.add_row(
        "VU Left", Text(render_level_bar(snapshot.vu_left, width=12), style=vu_l_style)
    )
    mixer_table.add_row(
        "VU Right", Text(render_level_bar(snapshot.vu_right, width=12), style=vu_r_style)
    )

    layout["mixer"].update(
        Panel(mixer_table, title="Acoustic Mixer & Telemetry", border_style="blue")
    )

    # --- Right panel: Live Scrolling Log Stream ---
    log_text = Text(no_wrap=True, overflow="ellipsis")
    if not snapshot.recent_lines:
        log_text.append(snapshot.waiting_message, style="dim italic")
    else:
        for idx, (kind, pitch_hz, content) in enumerate(snapshot.recent_lines):
            if idx > 0:
                log_text.append("\n")
            tag = f"[{pitch_hz:5.0f}Hz] " if pitch_hz is not None else "[  --- ] "
            style = _KIND_STYLES.get(kind or "normal", "dim white")
            log_text.append(tag, style="dim cyan" if pitch_hz is not None else "dim")
            log_text.append(content, style=style)
    log_title = f"Live Log Stream [filter:{snapshot.filter_mode.upper()}]"
    if snapshot.paused:
        log_title += " [PAUSED]"
    layout["logs"].update(
        Panel(log_text, title=log_title, border_style="yellow" if snapshot.paused else "green")
    )

    # --- Footer ---
    if snapshot.status_banner:
        footer_text = Text(snapshot.status_banner, justify="center", style="bold green")
        layout["footer"].update(Panel(footer_text, border_style="green"))
    else:
        footer_text = Text(justify="center", no_wrap=True, overflow="ellipsis")
        controls = (
            ("m", "Mute"),
            ("+/-", "Vol"),
            ("d", "Drone"),
            ("i", "Timbre"),
            ("p", "Profile"),
            ("s", "Scale"),
            ("f", "Filter"),
            ("Space", "Pause"),
            ("t", "Test"),
        )
        for idx, (key, label) in enumerate(controls):
            if idx > 0:
                footer_text.append("  ")
            footer_text.append(f"[{key}]", style="bold cyan")
            footer_text.append(f" {label}", style="dim")
        layout["footer"].update(Panel(footer_text, border_style="dim"))
    return layout


def _stream_is_tty(stream: object) -> bool:
    fn = getattr(stream, "isatty", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            return False
    return False


class TuiConsole:
    """Thread-safe manager for the full-screen Rich ``Live`` acoustic console on ``stderr``."""

    def __init__(
        self,
        err_stream: TextIO,
        *,
        profile: str,
        audio_mode: str,
        scale: str = "none",
        timbre: str = "synth",
        volume: float = 0.6,
        drone_on: bool = False,
        normal_muted: bool = False,
        reverb: float = 0.2,
        max_log_lines: int = 28,
        waiting_message: str = "Waiting for log events...",
        refresh_interval_s: float = 0.08,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._err_stream = err_stream
        self._is_tty = _stream_is_tty(err_stream)
        self._console = Console(file=err_stream, highlight=False, markup=False)
        self._live: Live | None = None
        self._refresh_interval_s = max(0.04, float(refresh_interval_s))
        self._clock = clock
        self._waiting_message = waiting_message
        self._last_refresh: float = 0.0
        self._lock = threading.Lock()
        self._recent: deque[tuple[str | None, float | None, str]] = deque(maxlen=max_log_lines * 3)
        self._max_visible = max_log_lines
        self._filter_mode: str = "all"
        self._paused: bool = False
        self._frozen_lines: tuple[tuple[str | None, float | None, str], ...] = ()
        self._last_pitch_hz: float | None = None
        self._last_pan: float = 0.0
        self._last_kind: str | None = None
        self._initial = TuiSnapshot(
            profile=profile,
            audio_mode=audio_mode,
            scale=scale,
            timbre=timbre,
            volume=volume,
            muted=False,
            drone_on=drone_on,
            drone_tension=0.0,
            normal_muted=normal_muted,
            reverb=reverb,
            lines_read=0,
            rate_lps=0.0,
            stats=ThrottleStats(),
            played_events=0,
            waiting_message=waiting_message,
        )

    @property
    def filter_mode(self) -> str:
        with self._lock:
            return self._filter_mode

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def cycle_filter(self) -> str:
        """Cycle the right-hand log filter between ``all``, ``warn+``, and ``error``."""
        with self._lock:
            idx = _FILTER_MODES.index(self._filter_mode)
            self._filter_mode = _FILTER_MODES[(idx + 1) % len(_FILTER_MODES)]
            return self._filter_mode

    def toggle_pause(self) -> bool:
        """Freeze or resume scrolling of the right-hand log panel while audio keeps running."""
        with self._lock:
            self._paused = not self._paused
            if self._paused:
                self._frozen_lines = self._filtered_lines_locked()
            return self._paused

    def _filtered_lines_locked(self) -> tuple[tuple[str | None, float | None, str], ...]:
        if self._filter_mode == "warn+":
            rows = [r for r in self._recent if (r[0] or "") in _WARN_PLUS_KINDS]
        elif self._filter_mode == "error":
            rows = [r for r in self._recent if (r[0] or "") in _ERROR_ONLY_KINDS]
        else:
            rows = list(self._recent)
        return tuple(rows[-self._max_visible :])

    def start(self) -> None:
        """Start the full-screen Rich Live console."""
        if self._live is not None:
            return
        self._last_refresh = self._clock()
        self._live = Live(
            build_tui_layout(self._initial),
            console=self._console,
            screen=self._is_tty,
            refresh_per_second=12,
            transient=self._is_tty,
        )
        self._live.start()

    def push_line(
        self,
        line: str,
        *,
        kind: str | None,
        pitch_hz: float | None,
        pan: float | None = None,
    ) -> None:
        """Append a log line and acoustic metadata to the scrolling TUI feed."""
        cleaned = line.rstrip("\r\n")
        with self._lock:
            self._recent.append((kind, pitch_hz, cleaned[:160]))
            if pitch_hz is not None:
                self._last_pitch_hz = pitch_hz
                self._last_kind = kind
            if pan is not None:
                self._last_pan = pan

    def update(
        self,
        *,
        profile: str,
        audio_mode: str,
        scale: str,
        volume: float,
        muted: bool,
        drone_on: bool,
        drone_tension: float,
        normal_muted: bool,
        reverb: float,
        lines_read: int,
        rate_lps: float,
        stats: ThrottleStats,
        played_events: int,
        timbre: str = "synth",
        vu_levels: tuple[float, float] = (0.0, 0.0),
        anomalies: int = 0,
        last_metric_ms: float | None = None,
        history: Sequence[int] = (),
        status_banner: str | None = None,
        force: bool = False,
    ) -> None:
        """Refresh the TUI layout when the refresh interval has elapsed or ``force=True``."""
        if self._live is None:
            return
        now = self._clock()
        if not force and (now - self._last_refresh) < self._refresh_interval_s:
            return
        self._last_refresh = now

        with self._lock:
            recent_copy = self._frozen_lines if self._paused else self._filtered_lines_locked()
            filter_mode = self._filter_mode
            paused = self._paused
            last_pitch = self._last_pitch_hz
            last_pan = self._last_pan
            last_kind = self._last_kind

        snap = TuiSnapshot(
            profile=profile,
            audio_mode=audio_mode,
            scale=scale,
            timbre=timbre,
            volume=volume,
            muted=muted,
            drone_on=drone_on,
            drone_tension=drone_tension,
            normal_muted=normal_muted,
            reverb=reverb,
            lines_read=lines_read,
            rate_lps=rate_lps,
            stats=stats,
            played_events=played_events,
            vu_left=vu_levels[0],
            vu_right=vu_levels[1],
            filter_mode=filter_mode,
            paused=paused,
            anomalies=anomalies,
            last_metric_ms=last_metric_ms,
            last_pitch_hz=last_pitch,
            last_pan=last_pan,
            last_kind=last_kind,
            history=tuple(history),
            recent_lines=recent_copy,
            status_banner=status_banner,
            waiting_message=self._waiting_message,
        )
        self._live.update(build_tui_layout(snap), refresh=True)

    def wait_for_dismiss(self) -> None:
        """Wait for a single key press on interactive terminals before closing the TUI."""
        if not self._is_tty:
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                while msvcrt.kbhit():
                    msvcrt.getwch()
                msvcrt.getwch()
            else:
                with open("/dev/tty", encoding="utf-8") as tty_fh:
                    tty_fh.readline()
        except Exception:
            return

    def stop(self) -> None:
        """Exit the alternate screen cleanly and restore the terminal."""
        if self._live is not None:
            try:
                self._live.stop()
            finally:
                self._live = None
