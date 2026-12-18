"""Optional interactive keyboard shortcuts during live streaming (m, +, -, n, d, p, s, t)."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable


class HotkeyListener:
    """Background keyboard listener that reads single-key controls without stealing piped stdin.

    Keys:
        - ``m``: Toggle mute
        - ``+`` / ``=``: Increase volume (+0.1)
        - ``-``: Decrease volume (-0.1)
        - ``n``: Toggle ``mute_normal``
        - ``d``: Toggle ambient background drone
        - ``p``: Cycle built-in acoustic profiles
        - ``s``: Cycle musical scale quantization
        - ``t``: Play a quick test tone
    """

    def __init__(self, on_key: Callable[[str], object]) -> None:
        self._on_key = on_key
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="log-sonifier-hotkeys",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.3)
            self._thread = None

    def _run(self) -> None:
        if sys.platform == "win32":
            self._run_windows()
        else:
            self._run_posix()

    def _run_windows(self) -> None:
        if sys.platform != "win32":  # pragma: no cover - Windows-only branch
            return
        import msvcrt

        while not self._stop_event.is_set():
            try:
                if msvcrt.kbhit():
                    ch = str(msvcrt.getwch())
                    self._on_key(ch)
                else:
                    time.sleep(0.05)
            except Exception:
                return

    def _run_posix(self) -> None:  # pragma: no cover - POSIX-only tty branch
        if sys.platform == "win32":
            return
        try:
            import select
            import termios
            import tty

            tty_fd = os.open("/dev/tty", os.O_RDONLY)
        except OSError:
            return

        old_settings = None
        try:
            old_settings = termios.tcgetattr(tty_fd)
            tty.setcbreak(tty_fd)
            while not self._stop_event.is_set():
                ready, _, _ = select.select([tty_fd], [], [], 0.05)
                if ready:
                    data = os.read(tty_fd, 1)
                    if data:
                        self._on_key(data.decode("utf-8", errors="ignore"))
        except Exception:
            pass
        finally:
            if old_settings is not None:
                try:
                    termios.tcsetattr(tty_fd, termios.TCSADRAIN, old_settings)
                except Exception:
                    pass
            try:
                os.close(tty_fd)
            except OSError:
                pass


def handle_hotkey(
    key: str,
    *,
    toggle_mute: Callable[[], bool],
    adjust_volume: Callable[[float], float],
    toggle_normal: Callable[[], bool],
    play_test: Callable[[], None],
    toggle_drone: Callable[[], bool] | None = None,
    cycle_profile: Callable[[], str] | None = None,
    cycle_scale: Callable[[], str] | None = None,
    cycle_timbre: Callable[[], str] | None = None,
    cycle_filter: Callable[[], str] | None = None,
    toggle_pause: Callable[[], bool] | None = None,
    err_stream: object | None = None,
) -> str | None:
    """Dispatch a single hotkey press and return a short action name (or ``None``)."""
    if key == " " and toggle_pause is not None:
        toggle_pause()
        return "toggle_pause"
    k = key.lower()
    if k == "m":
        toggle_mute()
        return "mute"
    if k in ("+", "="):
        adjust_volume(0.1)
        return "volume_up"
    if k == "-":
        adjust_volume(-0.1)
        return "volume_down"
    if k == "n":
        toggle_normal()
        return "toggle_normal"
    if k == "d" and toggle_drone is not None:
        toggle_drone()
        return "toggle_drone"
    if k == "p" and cycle_profile is not None:
        cycle_profile()
        return "cycle_profile"
    if k == "s" and cycle_scale is not None:
        cycle_scale()
        return "cycle_scale"
    if k == "i" and cycle_timbre is not None:
        cycle_timbre()
        return "cycle_timbre"
    if k == "f" and cycle_filter is not None:
        cycle_filter()
        return "cycle_filter"
    if k == "t":
        play_test()
        return "test"
    _ = err_stream or sys.stderr
    return None
