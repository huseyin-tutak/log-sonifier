"""Timestamp-aware post-mortem log replay and multi-line stack trace coalescing."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

_ISO_TS_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?)"
)
_CLF_TS_RE = re.compile(
    r"(\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}(?:\s*[+-]\d{4})?)"
)
_SYSLOG_TS_RE = re.compile(
    r"\b([A-Z][a-z]{2}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\b"
)
_EPOCH_TS_RE = re.compile(
    r'(?:["\']?(?:ts|timestamp|time|epoch)["\']?\s*[:=]\s*)(\d{10,13}(?:\.\d+)?)\b',
    re.IGNORECASE,
)

_TRACE_START_RE = re.compile(
    r"^\s*(?:Traceback \(most recent call last\):|"
    r"[a-zA-Z0-9_.$]+(?:Exception|Error)(?::|\s|$)|"
    r"panic:|goroutine \d+ \[)",
    re.IGNORECASE,
)

_TRACE_CONTINUATION_RE = re.compile(
    r"^(?:\s+File \".*\", line \d+|"
    r"\s+at\s+\S+|"
    r"\s+\.\.\. \d+ more|"
    r"Caused by:|"
    r"\s{2,}\S|"
    r"\t\S)"
)


class StackTraceCoalescer:
    """Coalesces multi-line stack traces (Python/Java/Go/Node) into a single acoustic event.

    All lines are still forwarded verbatim to ``stdout``; only the acoustic trigger for
    indented continuation frames is suppressed so a 30-line traceback produces one clear
    error sound instead of dozens of clicks.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._in_trace: bool = False
        self.suppressed_frames: int = 0

    def should_suppress(self, line: str) -> bool:
        """Return ``True`` if ``line`` is a continuation frame of an active stack trace."""
        if not self.enabled:
            return False

        stripped = line.rstrip("\r\n")
        if not stripped:
            self._in_trace = False
            return False

        if self._in_trace:
            if _TRACE_CONTINUATION_RE.match(stripped):
                self.suppressed_frames += 1
                return True
            # Final exception line directly following Python indented frames (e.g. `ValueError: x`)
            if re.match(r"^[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt)\b", stripped):
                self._in_trace = False
                self.suppressed_frames += 1
                return True
            self._in_trace = False

        if _TRACE_START_RE.search(stripped):
            self._in_trace = True
            return False

        return False


def parse_timestamp_seconds(line: str) -> float | None:
    """Extract a log timestamp as POSIX seconds.

    Supports ISO-8601, Nginx/Apache Common Log Format (``18/Dec/2026:12:22:19 +0000``),
    RFC 3164 Syslog (``Dec 18 12:22:19``), and JSON/logfmt Unix epoch fields
    (``ts=1766060539.5`` or millisecond epochs).
    """
    match = _ISO_TS_RE.search(line)
    if match is not None:
        raw = match.group(1).replace(",", ".")
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(raw).timestamp()
        except ValueError:
            pass

    clf_match = _CLF_TS_RE.search(line)
    if clf_match is not None:
        raw_clf = clf_match.group(1).strip()
        for fmt in ("%d/%b/%Y:%H:%M:%S %z", "%d/%b/%Y:%H:%M:%S"):
            try:
                dt = datetime.strptime(raw_clf, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                return dt.timestamp()
            except ValueError:
                continue

    syslog_match = _SYSLOG_TS_RE.search(line)
    if syslog_match is not None:
        raw_sys = " ".join(syslog_match.group(1).split())
        year = datetime.now(UTC).year
        try:
            dt = datetime.strptime(f"{year} {raw_sys}", "%Y %b %d %H:%M:%S").replace(
                tzinfo=UTC
            )
            return dt.timestamp()
        except ValueError:
            pass

    epoch_match = _EPOCH_TS_RE.search(line)
    if epoch_match is not None:
        try:
            val = float(epoch_match.group(1))
            if val > 1e11:  # Millisecond Unix timestamp -> seconds
                val /= 1000.0
            return val
        except ValueError:
            pass

    return None


def detect_file_encoding(path: Path) -> str | None:
    """Detect UTF-16 LE/BE or UTF-8 BOM (common with Windows PowerShell ``>`` redirects)."""
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
    except OSError:
        return None
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    return None


_detect_file_encoding = detect_file_encoding


def _iter_replay_lines(path: Path) -> list[bytes]:
    encoding = detect_file_encoding(path)
    if encoding is not None:
        with path.open("r", encoding=encoding, errors="replace") as fh:
            return [line.encode("utf-8") for line in fh if line]
    with path.open("rb") as fh:
        return [raw for raw in fh if raw]


def replay_log_file(
    path: Path,
    on_line: Callable[[bytes], None],
    *,
    speed: float = 1.0,
    max_gap_s: float = 1.0,
    default_interval_s: float = 0.02,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Replay a historical log file honoring timestamp deltas scaled by ``speed``.

    Automatically handles UTF-8, UTF-8-BOM, and UTF-16 LE/BE files (such as logs
    captured with Windows PowerShell 5.1 ``>`` redirection).

    Args:
        path: Path to the log file to replay.
        on_line: Callback invoked with each raw line (``bytes``).
        speed: Playback speed multiplier (e.g. ``10.0`` plays 10x faster than real time).
        max_gap_s: Maximum wall-clock sleep between two consecutive lines after scaling.
        default_interval_s: Fallback delay (before speed scaling) when lines lack timestamps.
        sleep_fn: Injectable sleep function for deterministic tests.
    """
    if speed <= 0:
        raise ValueError(f"speed must be positive, got {speed}")
    if max_gap_s < 0:
        raise ValueError(f"max_gap_s must be non-negative, got {max_gap_s}")

    count = 0
    prev_ts: float | None = None

    for raw_line in _iter_replay_lines(path):
        text = raw_line.decode("utf-8", errors="replace")
        ts = parse_timestamp_seconds(text)

        if count > 0:
            if ts is not None and prev_ts is not None and ts >= prev_ts:
                delay = min(max_gap_s, (ts - prev_ts) / speed)
            else:
                delay = min(max_gap_s, default_interval_s / speed)
            if delay > 0.0005:
                sleep_fn(delay)

        if ts is not None:
            prev_ts = ts

        on_line(raw_line)
        count += 1

    return count
