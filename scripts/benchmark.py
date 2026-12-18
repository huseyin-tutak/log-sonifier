"""Throughput and latency benchmark for log-sonifier pass-through pipeline.

Measures sustained lines/sec and per-line overhead under high-density log floods
(default: 20,000 lines) with synthesis, throttling, and structured/regex matching active.

Example:
    python scripts/benchmark.py --lines 20000
"""

from __future__ import annotations

import argparse
import io
import time

from log_sonifier.cli import stream_logs
from log_sonifier.player import AudioPlayer
from log_sonifier.rules import RuleMatcher
from log_sonifier.throttle import EventThrottler


def run_benchmark(num_lines: int = 20_000, profile: str = "pentatonic") -> dict[str, float]:
    templates = (
        "2026-12-18T08:00:00.000Z INFO GET /api/v1/health 200 OK latency=6ms\n",
        "2026-12-18T08:00:00.001Z INFO POST /api/v1/search 200 OK latency=180ms\n",
        '{"level":"info","service":"auth","latency_ms":42,"msg":"token ok"}\n',
        "2026-12-18T08:00:00.002Z WARN slow query duration=490ms table=orders\n",
        "2026-12-18T08:00:00.003Z ERROR NullPointerException in Worker.run()\n",
    )
    payload = "".join(templates[i % len(templates)] for i in range(num_lines))
    in_stream = io.StringIO(payload)
    out_stream = io.StringIO()

    matcher = RuleMatcher(profile=profile)
    throttler = EventThrottler(max_events_per_sec=8.0)
    player = AudioPlayer(enable_audio=False, scale="pentatonic", reverb=0.2)

    player.start()
    t0 = time.perf_counter()
    lines = stream_logs(
        in_stream=in_stream,
        out_stream=out_stream,
        matcher=matcher,
        throttler=throttler,
        player=player,
    )
    elapsed_s = time.perf_counter() - t0
    player.stop(drain=True)

    assert out_stream.getvalue() == payload
    lps = lines / max(elapsed_s, 1e-9)
    avg_us = (elapsed_s / max(lines, 1)) * 1_000_000.0
    return {
        "lines": float(lines),
        "elapsed_s": elapsed_s,
        "lines_per_sec": lps,
        "avg_us_per_line": avg_us,
        "played": float(player.synthesized_events),
        "dropped": float(throttler.stats.total_dropped),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark log-sonifier throughput.")
    parser.add_argument("--lines", type=int, default=20_000, help="Lines to stream.")
    parser.add_argument("--profile", default="pentatonic", help="Profile to benchmark.")
    args = parser.parse_args()

    res = run_benchmark(num_lines=args.lines, profile=args.profile)
    print(f"Lines processed : {int(res['lines']):,}")
    print(f"Elapsed time    : {res['elapsed_s']:.4f} s")
    print(f"Throughput      : {res['lines_per_sec']:,.0f} lines/sec")
    print(f"Avg overhead    : {res['avg_us_per_line']:.2f} us/line")
    print(f"Played / Dropped: {int(res['played'])} / {int(res['dropped'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
