"""Built-in self-contained acoustic showcase generator (``log-sonifier demo``)."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from datetime import UTC, datetime

_NORMAL_EVENTS: tuple[tuple[str, str, int], ...] = (
    ("api-gateway", "GET /api/v1/health 200 OK", 6),
    ("api-gateway", "POST /api/v1/sessions 201 Created", 22),
    ("orders-svc", "GET /api/v1/orders?limit=25 200 OK", 78),
    ("search-svc", "POST /api/v1/search 200 OK", 185),
    ("worker-pool", "processed job_id=94821", 14),
    ("cache-redis", "cache hit key=user:4281", 3),
)

_WARN_EVENTS: tuple[tuple[str, str, int], ...] = (
    ("pg-primary", "slow query detected table=events", 480),
    ("billing-svc", "elevated upstream latency", 690),
    ("api-gateway", "retrying upstream request attempt=2/3", 310),
    ("orders-svc", "connection pool utilization at 86%", 260),
)

_ERROR_EVENTS: tuple[tuple[str, str, int], ...] = (
    ("pg-primary", "database connection refused host=pg-primary:5432", 950),
    ("orders-svc", "unhandled NullPointerException in OrderProcessor.handle()", 410),
    ("billing-svc", "TimeoutException upstream payment-service did not respond", 2400),
)


def _format_demo_line(service: str, level: str, message: str, latency_ms: int) -> bytes:
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    payload = {
        "ts": ts,
        "service": service,
        "level": level,
        "message": message,
        "latency_ms": latency_ms,
    }
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


def run_demo_stream(
    on_line: Callable[[bytes], None],
    *,
    duration_s: float = 15.0,
    seed: int = 42,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Emit a paced multi-service log showcase covering normal, burst, storm, and recovery."""
    if duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")

    rng = random.Random(seed)
    start = clock()
    end = start + duration_s
    burst_start = start + duration_s * 0.30
    burst_end = start + duration_s * 0.55
    anomaly_at = start + duration_s * 0.24
    novel_at = start + duration_s * 0.65

    sent_anomaly = False
    sent_novel = False
    count = 0

    while True:
        now = clock()
        if now >= end:
            break

        if not sent_anomaly and now >= anomaly_at:
            sent_anomaly = True
            on_line(_format_demo_line("reports-svc", "INFO", "GET /api/v1/export 200 OK", 1920))
            count += 1
            sleep_fn(0.18)
            continue

        if not sent_novel and now >= novel_at:
            sent_novel = True
            on_line(
                _format_demo_line(
                    "auth-svc", "WARN", "new JWKS rotation key_id=k2026 activated", 145
                )
            )
            count += 1
            sleep_fn(0.18)
            continue

        in_burst = burst_start <= now <= burst_end
        if in_burst:
            roll = rng.random()
            if roll < 0.24:
                svc, msg, lat = rng.choice(_ERROR_EVENTS)
                level = "ERROR"
            elif roll < 0.52:
                svc, msg, lat = rng.choice(_WARN_EVENTS)
                level = "WARN"
            else:
                svc, msg, lat = rng.choice(_NORMAL_EVENTS)
                level = "INFO"
            delay = 0.035
        else:
            # Keep the tail phase error-free so recovery melody plays smoothly after the burst.
            in_recovery_tail = now > burst_end
            roll = rng.random()
            if not in_recovery_tail and roll < 0.06:
                svc, msg, lat = rng.choice(_ERROR_EVENTS)
                level = "ERROR"
            elif roll < 0.20:
                svc, msg, lat = rng.choice(_WARN_EVENTS)
                level = "WARN"
            else:
                svc, msg, lat = rng.choice(_NORMAL_EVENTS)
                level = "INFO"
            delay = 0.16

        jitter = max(1, int(lat + rng.randint(-5, 10)))
        on_line(_format_demo_line(svc, level, msg, jitter))
        count += 1
        remaining = end - clock()
        if remaining <= 0:
            break
        sleep_fn(min(delay, remaining))

    return count
