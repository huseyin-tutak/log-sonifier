"""Generate realistic streaming server logs for demoing and testing log-sonifier.

Example:
    python scripts/fake_logs.py | log-sonifier --profile ambient
    python scripts/fake_logs.py --duration 8 | log-sonifier --no-audio --record demo.wav
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from datetime import UTC, datetime

INFO_MESSAGES = (
    "GET /api/v1/health 200 OK latency=4ms",
    "POST /api/v1/sessions 201 Created latency=19ms",
    "worker-3 processed job_id=94821 in 12ms",
    "cache hit key=user:4281 ttl=540s",
    "GET /api/v1/orders?limit=25 200 OK latency=85ms",
    "POST /api/v1/search 200 OK latency=240ms",
    "GET /api/v1/reports/export 200 OK latency=410ms",
    "heartbeat ok active_connections=42",
)

WARN_MESSAGES = (
    "WARN connection pool utilization at 84%",
    "WARNING slow query detected duration=480ms table=events",
    "WARN elevated upstream latency=720ms service=billing",
    "WARN retrying upstream request attempt=2/3",
    "DEPRECATED endpoint /v0/metrics accessed by client=legacy-agent",
)

ERROR_MESSAGES = (
    "ERROR database connection refused host=pg-primary:5432",
    "CRITICAL disk space threshold exceeded mount=/var/log",
    "TimeoutException upstream payment-service did not respond within 5000ms",
    "ERROR unhandled NullPointerException in OrderProcessor.handle()",
)


def _format_line(message: str) -> str:
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return f"{ts} {message}\n"


def emit_logs(
    *,
    duration_s: float = 12.0,
    rate_lps: float = 6.0,
    include_burst: bool = True,
    seed: int | None = None,
) -> None:
    rng = random.Random(seed)
    start = time.monotonic()
    burst_start = duration_s * 0.45
    burst_end = duration_s * 0.65

    try:
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= duration_s:
                break

            in_burst = include_burst and (burst_start <= elapsed <= burst_end)
            current_rate = max(rate_lps, 120.0) if in_burst else rate_lps

            roll = rng.random()
            if in_burst and roll < 0.03:
                msg = rng.choice(ERROR_MESSAGES)
            elif not in_burst and roll < 0.08:
                msg = rng.choice(ERROR_MESSAGES)
            elif roll < 0.22:
                msg = rng.choice(WARN_MESSAGES)
            else:
                msg = f"INFO {rng.choice(INFO_MESSAGES)}"

            sys.stdout.write(_format_line(msg))
            sys.stdout.flush()
            time.sleep(1.0 / current_rate)
    except (BrokenPipeError, KeyboardInterrupt):
        return


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit fake server logs to stdout.")
    parser.add_argument(
        "--duration",
        type=float,
        default=12.0,
        help="Total stream duration in seconds (default: 12.0).",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=6.0,
        help="Baseline lines per second outside burst window (default: 6.0).",
    )
    parser.add_argument(
        "--no-burst",
        action="store_true",
        help="Disable the simulated high-rate traffic burst.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional PRNG seed for deterministic output.",
    )
    args = parser.parse_args()

    emit_logs(
        duration_s=args.duration,
        rate_lps=max(0.5, args.rate),
        include_burst=not args.no_burst,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
