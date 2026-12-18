"""Session telemetry aggregation and JSON / Markdown report export."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from log_sonifier.throttle import ThrottleStats


class SessionReport:
    """Collects per-session counts and latency percentiles (p50/p95/p99) for export."""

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
        self.anomalies: int = 0
        self.idle_alerts: int = 0

    def record_latency(self, value_ms: float) -> None:
        self._latencies.append(float(value_ms))

    def record_anomaly(self) -> None:
        self.anomalies += 1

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
            "error_rate_pct": round(error_rate_pct, 2),
            "incidents": stats.incident_emitted,
            "anomalies": self.anomalies,
            "idle_alerts": idle_alerts + self.idle_alerts,
            "latency_ms": latency_summary,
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
