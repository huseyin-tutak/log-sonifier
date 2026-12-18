"""Non-blocking webhook (Slack/Discord/generic) and desktop notification dispatcher."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable


def _default_post_json(url: str, payload: dict[str, object], timeout: float = 5.0) -> None:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "log-sonifier",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout):
        pass


def _send_desktop_notification(title: str, message: str) -> None:
    """Best-effort OS desktop notification (never raises on headless systems)."""
    try:
        if sys.platform == "darwin" and shutil.which("osascript"):
            safe_title = title.replace('"', "'")
            safe_msg = message.replace('"', "'")
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'display notification "{safe_msg}" with title "{safe_title}"',
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        elif os.name != "nt" and shutil.which("notify-send"):
            subprocess.run(
                ["notify-send", title, message],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        elif os.name == "nt":
            # Lightweight bell fallback without spawning slow PowerShell popups in CI.
            sys.stderr.write("\a")
            sys.stderr.flush()
    except Exception:
        pass


class AlertNotifier:
    """Rate-limited, non-blocking dispatcher for incident, anomaly, and idle alerts."""

    def __init__(
        self,
        *,
        webhook_url: str | None = None,
        desktop: bool = False,
        cooldown_s: float = 30.0,
        sender: Callable[[str, dict[str, object]], None] | None = None,
        desktop_sender: Callable[[str, str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cooldown_s < 0:
            raise ValueError(f"cooldown_s must be non-negative, got {cooldown_s}")
        self.webhook_url = webhook_url
        self.desktop = desktop
        self.cooldown_s = float(cooldown_s)
        self._sender = sender if sender is not None else _default_post_json
        self._desktop_sender = (
            desktop_sender if desktop_sender is not None else _send_desktop_notification
        )
        self._clock = clock

        self._queue: queue.Queue[tuple[str, str, dict[str, object]] | None] = queue.Queue(
            maxsize=32
        )
        self._last_sent: dict[str, float] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.sent_count: int = 0
        self.error_count: int = 0

    @property
    def enabled(self) -> bool:
        return bool(self.webhook_url) or self.desktop

    def start(self) -> None:
        if not self.enabled or (self._thread is not None and self._thread.is_alive()):
            return
        self._thread = threading.Thread(
            target=self._worker,
            name="log-sonifier-notify",
            daemon=True,
        )
        self._thread.start()

    def notify(
        self,
        category: str,
        title: str,
        message: str,
        *,
        metadata: dict[str, object] | None = None,
    ) -> bool:
        """Enqueue a notification if not within cooldown for ``category``."""
        if not self.enabled:
            return False
        now = self._clock()
        with self._lock:
            prev = self._last_sent.get(category)
            if prev is not None and (now - prev) < self.cooldown_s:
                return False
            self._last_sent[category] = now

        payload: dict[str, object] = {
            "text": f"[{title}] {message}",  # Slack-compatible
            "content": f"**{title}** — {message}",  # Discord-compatible
            "event": category,
            "title": title,
            "message": message,
            "metadata": metadata or {},
        }
        try:
            self._queue.put_nowait((title, message, payload))
            return True
        except queue.Full:
            return False

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            title, message, payload = item
            try:
                if self.webhook_url:
                    self._sender(self.webhook_url, payload)
                if self.desktop:
                    self._desktop_sender(title, message)
                self.sent_count += 1
            except Exception:
                self.error_count += 1
            finally:
                self._queue.task_done()

    def stop(self) -> None:
        if self._thread is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=2.0)
            self._thread = None
