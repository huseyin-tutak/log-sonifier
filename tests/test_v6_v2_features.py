"""Tests for v2.0.0 OpenTelemetry OTLP receiver, NoveltyDetector, and Web v3 Stereo Radar/Mixer."""

from __future__ import annotations

import gzip
import io
import json
import urllib.request

import pytest

from log_sonifier.cli import main
from log_sonifier.novelty import NoveltyDetector, extract_log_template
from log_sonifier.otlp import OTLPReceiver, parse_otlp_logs_payload, parse_otlp_spec
from log_sonifier.rules import PRIORITY_WARN, RuleMatcher, SoundEvent
from log_sonifier.web import WebBridgeServer, format_prometheus_metrics


class _FakeClock:
    def __init__(self, start: float = 10.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# ---------------------------------------------------------------------------
# 1. OpenTelemetry OTLP/HTTP JSON Log Receiver
# ---------------------------------------------------------------------------


def test_parse_otlp_spec_and_payload() -> None:
    assert parse_otlp_spec("4318") == ("127.0.0.1", 4318)
    assert parse_otlp_spec("0.0.0.0:4319") == ("0.0.0.0", 4319)
    with pytest.raises(ValueError):
        parse_otlp_spec("bad:port")

    payload = {
        "resourceLogs": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "checkout-api"}},
                    ]
                },
                "scopeLogs": [
                    {
                        "logRecords": [
                            {
                                "severityNumber": 17,
                                "body": {"stringValue": "database pool exhausted"},
                                "attributes": [
                                    {
                                        "key": "http.server.duration",
                                        "value": {"doubleValue": 612.5},
                                    },
                                    {
                                        "key": "http.response.status_code",
                                        "value": {"intValue": 503},
                                    },
                                ],
                            },
                            {
                                "severityText": "warn",
                                "body": {"stringValue": "retrying upstream"},
                            },
                        ]
                    }
                ],
            }
        ]
    }
    lines = parse_otlp_logs_payload(payload)
    assert len(lines) == 2

    rec1 = json.loads(lines[0])
    assert rec1["service"] == "checkout-api"
    assert rec1["level"] == "ERROR"
    assert rec1["latency_ms"] == pytest.approx(612.5)
    assert rec1["status"] == 503

    rec2 = json.loads(lines[1])
    assert rec2["level"] == "WARN"
    assert rec2["message"] == "retrying upstream"


def test_otlp_receiver_http_json_and_gzip_roundtrip() -> None:
    received: list[bytes] = []
    rx = OTLPReceiver("127.0.0.1:0", on_line=received.append)
    url = rx.start()
    try:
        assert rx.wait_ready(timeout=2.0)

        # Health check
        health_url = f"http://127.0.0.1:{rx.bound_port}/health"
        with urllib.request.urlopen(health_url, timeout=2.0) as resp:
            assert resp.status == 200
            assert b'"ok"' in resp.read()

        payload = {
            "resourceLogs": [
                {
                    "resource": {
                        "attributes": [{"key": "service.name", "value": {"stringValue": "billing"}}]
                    },
                    "scopeLogs": [
                        {
                            "logRecords": [
                                {
                                    "severityText": "ERROR",
                                    "body": {"stringValue": "stripe timeout"},
                                }
                            ]
                        }
                    ],
                }
            ]
        }
        raw = json.dumps(payload).encode("utf-8")

        # Plain JSON POST
        req1 = urllib.request.Request(
            url, data=raw, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req1, timeout=2.0) as r1:
            assert r1.status == 200
            assert b"partialSuccess" in r1.read()

        # Gzipped JSON POST
        gz = gzip.compress(raw)
        req2 = urllib.request.Request(
            url,
            data=gz,
            headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=2.0) as r2:
            assert r2.status == 200

        assert rx.records_received == 2
        assert len(received) == 2
        parsed = json.loads(received[0].decode("utf-8"))
        assert parsed["service"] == "billing"
        assert parsed["level"] == "ERROR"
    finally:
        rx.stop()


# ---------------------------------------------------------------------------
# 2. Zero-Config Novelty Detector (Drain-inspired Template Learning)
# ---------------------------------------------------------------------------


def test_extract_log_template_normalizes_variable_fields() -> None:
    t1 = extract_log_template(
        "2026-12-18T12:00:01Z INFO GET /orders user=42 ip=10.0.0.5 latency=18ms"
    )
    t2 = extract_log_template(
        "2026-12-18T12:00:09Z INFO GET /orders user=999 ip=192.168.1.4 latency=420ms"
    )
    assert t1 == t2


def test_novelty_detector_warmup_discovery_and_rate_limit() -> None:
    clock = _FakeClock()
    det = NoveltyDetector(warmup_lines=4, min_interval_s=1.0, clock=clock)

    # First 4 lines silently warm up baseline vocabulary.
    for i in range(4):
        assert det.observe_line(f"2026-12-18T12:00:0{i}Z INFO health ok latency={i}ms") is None
    assert det.unique_templates == 1
    assert det.novelties_detected == 0

    # Familiar template after warmup -> None
    assert det.observe_line("2026-12-18T12:00:05Z INFO health ok latency=12ms") is None

    # Brand-new template after warmup -> NoveltyHit!
    hit = det.observe_line("2026-12-18T12:00:06Z WARN circuit breaker OPEN for payments")
    assert hit is not None
    assert det.novelties_detected == 1
    assert det.unique_templates == 2

    ev = NoveltyDetector.build_event(hit, pan=-0.3, service="payments")
    assert ev.kind == "novelty"
    assert ev.service == "payments"
    assert ev.arpeggio_step_ms > 0

    # Immediate second brand-new template is rate-limited within min_interval_s.
    clock.advance(0.2)
    assert det.observe_line("2026-12-18T12:00:07Z CRITICAL disk read-only") is None

    # After min_interval_s elapses, next brand-new template triggers.
    clock.advance(1.2)
    hit2 = det.observe_line("2026-12-18T12:00:09Z FATAL kernel OOM killer invoked")
    assert hit2 is not None
    assert det.novelties_detected == 2


# ---------------------------------------------------------------------------
# 3. Service Propagation, Web Bridge v3 (Stereo Radar + Mixer) & CLI --novelty
# ---------------------------------------------------------------------------


def test_structured_service_flows_to_web_v3_radar_and_mixer() -> None:
    matcher = RuleMatcher(profile="pentatonic")
    ev = matcher.match('{"service": "billing", "level": "warn", "latency_ms": 420}')
    assert ev is not None
    assert ev.service == "billing"
    assert ev.pan != 0.0

    bridge = WebBridgeServer("127.0.0.1:0")
    url = bridge.start()
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="radar"' in html
        assert 'id="mixer"' in html
        assert "shouldPlayService" in html
        assert "STEREO RADAR" in html

        sub = bridge._register()
        bridge.publish(
            SoundEvent("warn", 293.66, 130.0, 0.25, "triangle", PRIORITY_WARN, service="billing"),
            line_preview="WARN billing lag",
        )
        data = json.loads(sub.get(timeout=1.0) or "{}")
        assert data["service"] == "billing"
        bridge._unregister(sub)
    finally:
        bridge.stop()

    prom = format_prometheus_metrics(
        {"log_sonifier_novelties_total": 3.0, "log_sonifier_unique_templates": 12.0}
    )
    assert "log_sonifier_novelties_total 3.0" in prom
    assert "log_sonifier_unique_templates 12.0" in prom


def test_cli_novelty_mode_detects_new_template_end_to_end() -> None:
    sample = (
        "INFO GET /health 200 OK latency=4ms\n"
        "INFO GET /health 200 OK latency=6ms\n"
        "INFO GET /health 200 OK latency=5ms\n"
        "INFO GET /health 200 OK latency=7ms\n"
        "WARN unexpected cache eviction cascade in shard=west\n"
    )
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        [
            "--no-audio",
            "--no-auto-config",
            "--novelty",
            "--novelty-warmup",
            "3",
            "--summary",
        ],
        stdin=io.StringIO(sample),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert out.getvalue() == sample
    assert "novelties=1" in err.getvalue()


def test_cli_demo_subcommand_runs_self_contained_showcase() -> None:
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["demo", "--duration", "0.35", "--no-audio", "--no-hold", "--no-tui"],
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert '"service":' in out.getvalue()
    assert "[log-sonifier] lines=" in err.getvalue()
