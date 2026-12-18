"""Session telemetry aggregation and JSON / Markdown report export."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from log_sonifier.hud import render_sparkline
from log_sonifier.throttle import ThrottleStats, normalize_message_signature


class SessionReport:
    """Collects per-session counts, latency percentiles, top error/warn signatures, and timeline."""

    def __init__(
        self,
        *,
        profile: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.profile = profile
        self._clock = clock
        self._started_at: float = clock()
        self._latencies: list[float] = []
        self._error_signatures: Counter[str] = Counter()
        self._warn_signatures: Counter[str] = Counter()
        self._error_buckets: dict[int, int] = {}
        self.anomalies: int = 0
        self.idle_alerts: int = 0

    def record_latency(self, value_ms: float) -> None:
        self._latencies.append(float(value_ms))

    def record_anomaly(self) -> None:
        self.anomalies += 1

    def record_signature(self, kind: str, line: str) -> None:
        """Record a normalized error or warning message signature for Top-N reporting."""
        sig = normalize_message_signature(line)
        if not sig:
            return
        if kind in ("error", "incident"):
            if len(self._error_signatures) < 2048 or sig in self._error_signatures:
                self._error_signatures[sig] += 1
            bucket = int(max(0.0, self._clock() - self._started_at))
            self._error_buckets[bucket] = self._error_buckets.get(bucket, 0) + 1
        elif kind == "warn":
            if len(self._warn_signatures) < 2048 or sig in self._warn_signatures:
                self._warn_signatures[sig] += 1

    def _build_error_timeline(self, duration_s: float) -> list[int]:
        if not self._error_buckets:
            return []
        max_sec = max(int(duration_s), max(self._error_buckets))
        # Downsample into at most 24 buckets for compact sparkline rendering.
        total_secs = max_sec + 1
        buckets = min(24, max(1, total_secs))
        bin_size = total_secs / buckets
        series = [0] * buckets
        for sec, count in self._error_buckets.items():
            idx = min(buckets - 1, int(sec / bin_size))
            series[idx] += count
        return series

    def build_dict(
        self,
        *,
        lines_read: int,
        stats: ThrottleStats,
        played_events: int,
        idle_alerts: int = 0,
    ) -> dict[str, object]:
        duration_s = max(0.001, self._clock() - self._started_at)
        error_rate_pct = (stats.error_seen / lines_read) * 100.0 if lines_read > 0 else 0.0

        latency_summary: dict[str, float] | None = None
        if self._latencies:
            arr = np.asarray(self._latencies, dtype=np.float64)
            latency_summary = {
                "count": float(arr.size),
                "min_ms": round(float(np.min(arr)), 2),
                "mean_ms": round(float(np.mean(arr)), 2),
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "p99_ms": round(float(np.percentile(arr, 99)), 2),
                "max_ms": round(float(np.max(arr)), 2),
            }

        top_errors = [
            {"signature": sig, "count": cnt}
            for sig, cnt in self._error_signatures.most_common(5)
        ]
        top_warnings = [
            {"signature": sig, "count": cnt}
            for sig, cnt in self._warn_signatures.most_common(5)
        ]
        error_timeline = self._build_error_timeline(duration_s)

        return {
            "profile": self.profile,
            "duration_s": round(duration_s, 3),
            "lines_read": lines_read,
            "avg_lines_per_sec": round(lines_read / duration_s, 2),
            "matched": stats.total_seen,
            "played": played_events,
            "throttled": stats.total_dropped,
            "warnings": stats.warn_seen,
            "errors": stats.error_seen,
            "unique_errors": stats.unique_errors,
            "error_rate_pct": round(error_rate_pct, 2),
            "incidents": stats.incident_emitted,
            "anomalies": self.anomalies,
            "idle_alerts": idle_alerts + self.idle_alerts,
            "latency_ms": latency_summary,
            "top_errors": top_errors,
            "top_warnings": top_warnings,
            "error_timeline": error_timeline,
        }

    def render_markdown(self, data: dict[str, object]) -> str:
        lines = [
            "# `log-sonifier` Session Report",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Profile | `{data['profile']}` |",
            f"| Duration | {data['duration_s']} s |",
            f"| Lines Read | {data['lines_read']} ({data['avg_lines_per_sec']} lines/s) |",
            f"| Played / Throttled | {data['played']} / {data['throttled']} |",
            f"| Warnings | {data['warnings']} |",
            f"| Errors | {data['errors']} ({data['error_rate_pct']}%) |",
            f"| Incidents (Error Storms) | {data['incidents']} |",
            f"| Statistical Anomalies | {data['anomalies']} |",
            f"| Idle Alerts | {data['idle_alerts']} |",
        ]
        timeline = data.get("error_timeline")
        if isinstance(timeline, list) and timeline:
            int_series = [int(v) for v in timeline]
            lines.append(f"| Error Density | `{render_sparkline(int_series)}` |")

        lat = data.get("latency_ms")
        if isinstance(lat, dict):
            lines.extend(
                [
                    "",
                    "## Latency Percentiles",
                    "",
                    "| Count | Min | Mean | p50 | p95 | p99 | Max |",
                    "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                    (
                        f"| {int(lat['count'])} | {lat['min_ms']} ms | {lat['mean_ms']} ms | "
                        f"{lat['p50_ms']} ms | {lat['p95_ms']} ms | {lat['p99_ms']} ms | "
                        f"{lat['max_ms']} ms |"
                    ),
                ]
            )

        top_errors = data.get("top_errors")
        if isinstance(top_errors, list) and top_errors:
            lines.extend(
                ["", "## Top Error Signatures", "", "| Count | Signature |", "| :---: | :--- |"]
            )
            for item in top_errors:
                if isinstance(item, dict):
                    sig = str(item["signature"]).replace("|", "\\|")
                    lines.append(f"| {item['count']} | `{sig}` |")

        top_warnings = data.get("top_warnings")
        if isinstance(top_warnings, list) and top_warnings:
            lines.extend(
                ["", "## Top Warning Signatures", "", "| Count | Signature |", "| :---: | :--- |"]
            )
            for item in top_warnings:
                if isinstance(item, dict):
                    sig = str(item["signature"]).replace("|", "\\|")
                    lines.append(f"| {item['count']} | `{sig}` |")

        lines.append("")
        return "\n".join(lines)

    def write(
        self,
        path: str | Path,
        *,
        lines_read: int,
        stats: ThrottleStats,
        played_events: int,
        idle_alerts: int = 0,
    ) -> Path:
        """Write the report to ``path`` (Markdown for ``.md``, JSON otherwise)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        data = self.build_dict(
            lines_read=lines_read,
            stats=stats,
            played_events=played_events,
            idle_alerts=idle_alerts,
        )
        if out_path.suffix.lower() in (".md", ".markdown"):
            out_path.write_text(self.render_markdown(data), encoding="utf-8")
        else:
            out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return out_path
