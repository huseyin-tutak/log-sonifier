"""Comprehensive unit and integration tests for v0.3.0 features."""

from __future__ import annotations

import io
import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from log_sonifier.anomaly import AnomalyDetector
from log_sonifier.cli import follow_files, main
from log_sonifier.completions import SUPPORTED_SHELLS, generate_completions
from log_sonifier.init_wizard import render_toml_config, run_init_wizard
from log_sonifier.network import NetworkListener, parse_listen_spec
from log_sonifier.notify import AlertNotifier
from log_sonifier.player import AmbientDrone, AudioMixer, AudioPlayer
from log_sonifier.replay import (
    StackTraceCoalescer,
    parse_timestamp_seconds,
    replay_log_file,
)
from log_sonifier.report import SessionReport
from log_sonifier.rules import (
    PRIORITY_ERROR,
    PRIORITY_NORMAL,
    RuleMatcher,
    SoundEvent,
)
from log_sonifier.synth import (
    DEFAULT_SAMPLE_RATE,
    synthesize_arpeggio,
    synthesize_event,
)
from log_sonifier.throttle import EventThrottler, ThrottleStats
from log_sonifier.web import (
    WebBridgeServer,
    format_prometheus_metrics,
    parse_web_spec,
)


class TestArpeggioDroneAndDucking:
    def test_synthesize_arpeggio_length_bounds_and_event_integration(self) -> None:
        freqs = (523.25, 659.25, 783.99)
        buf = synthesize_arpeggio(freqs, 100.0, step_ms=40.0, gain=0.8, sample_rate=16000)

        expected = int(round(16000 * 0.1)) + 2 * int(round(16000 * 0.04))
        assert buf.dtype == np.float32
        assert buf.size == expected
        assert np.all(np.isfinite(buf))
        assert float(np.min(buf)) >= -1.0
        assert float(np.max(buf)) <= 1.0

        ev = SoundEvent(
            "success",
            523.25,
            100.0,
            0.3,
            chord_pitches_hz=(659.25, 783.99),
            arpeggio_step_ms=40.0,
        )
        rendered = synthesize_event(ev, sample_rate=16000)
        assert rendered.size == expected

    def test_ambient_drone_is_phase_continuous_and_tension_reactive(self) -> None:
        drone = AmbientDrone(sample_rate=16000, channels=2, gain=0.1)
        c1 = drone.render(256)
        c2 = drone.render(256)
        assert c1.shape == (256, 2)
        assert float(np.max(np.abs(c1))) < 0.2
        # Adjacent samples across chunk boundary must be smooth (no phase pop).
        assert abs(float(c2[0, 0] - c1[-1, 0])) < 0.02

        drone.set_tension(1.0)
        assert drone.tension == pytest.approx(1.0)
        tense = drone.render(512)
        assert tense.shape == (512, 2)
        assert float(np.max(np.abs(tense))) > 0.01

    def test_sidechain_ducking_attenuates_low_priority_during_error(self) -> None:
        mixer_plain = AudioMixer(max_voices=8, channels=1, ducking=False)
        mixer_duck = AudioMixer(max_voices=8, channels=1, ducking=True, duck_level=0.2)

        normal_sig = np.full(200, 0.4, dtype=np.float32)
        error_sig = np.full(100, 0.2, dtype=np.float32)

        mixer_plain.add(normal_sig, priority=PRIORITY_NORMAL)
        mixer_plain.add(error_sig, priority=PRIORITY_ERROR)

        mixer_duck.add(normal_sig, priority=PRIORITY_NORMAL)
        mixer_duck.add(error_sig, priority=PRIORITY_ERROR)

        out_plain = mixer_plain.read(100)
        out_duck = mixer_duck.read(100)
        # During the ERROR voice, ducked mix has strictly lower energy than unducked mix.
        assert float(np.mean(out_duck)) < float(np.mean(out_plain))

        # After ERROR finishes, ducking recovers smoothly upward across the next block.
        recovered = mixer_duck.read(100)
        assert float(recovered[-1]) > float(recovered[0])


class TestAnomalyDetection:
    def test_z_score_detects_latency_spike_and_respects_cooldown(self) -> None:
        now = 0.0

        def clock() -> float:
            return now

        detector = AnomalyDetector(
            window_size=30,
            min_samples=10,
            z_threshold=3.0,
            min_delta_ms=40.0,
            cooldown_s=2.0,
            clock=clock,
        )

        # Steady calm baseline around 20ms -> no anomalies.
        for i in range(15):
            assert detector.observe_metric(18.0 + (i % 4)) is None

        # Sudden 420ms spike triggers an anomaly hit.
        now = 1.0
        hit = detector.observe_metric(420.0)
        assert hit is not None
        assert hit.z_score >= 3.0
        assert detector.anomalies_detected == 1

        ev = AnomalyDetector.build_event(hit, pan=0.2)
        assert ev.kind == "anomaly"
        assert ev.arpeggio_step_ms > 0
        assert ev.pan == 0.2

        # Immediate second spike within cooldown is suppressed.
        now = 1.5
        assert detector.observe_metric(500.0) is None

        # Spike after cooldown fires again.
        now = 4.0
        assert detector.observe_metric(900.0) is not None


class TestMultiFileNetworkAndWeb:
    def test_follow_files_streams_multiple_sources_with_prefixes(self, tmp_path: Path) -> None:
        f1 = tmp_path / "api.log"
        f2 = tmp_path / "db.log"
        f1.write_text("INFO api started\n", encoding="utf-8")
        f2.write_text("ERROR db locked\n", encoding="utf-8")

        class _BinOut:
            def __init__(self) -> None:
                self.buffer = io.BytesIO()

        out = _BinOut()
        matcher = RuleMatcher(profile="ambient")
        throttler = EventThrottler(max_events_per_sec=20.0)
        player = AudioPlayer(enable_audio=False)
        player.start()
        stop_flag = False

        def _stopper() -> None:
            time.sleep(0.15)
            nonlocal stop_flag
            stop_flag = True

        t = threading.Thread(target=_stopper)
        t.start()
        try:
            total = follow_files(
                [f1, f2],
                out_stream=out,  # type: ignore[arg-type]
                matcher=matcher,
                throttler=throttler,
                player=player,
                from_start=True,
                prefix_source=True,
                poll_interval_s=0.02,
                stop_predicate=lambda: stop_flag,
            )
        finally:
            t.join()
            player.stop(drain=True)

        rendered = out.buffer.getvalue().decode("utf-8")
        assert total == 2
        assert "[api.log] INFO api started" in rendered
        assert "[db.log] ERROR db locked" in rendered

    def test_network_listener_udp_and_tcp(self) -> None:
        assert parse_listen_spec("udp:5514") == ("udp", "127.0.0.1", 5514)
        assert parse_listen_spec("tcp:0.0.0.0:6000") == ("tcp", "0.0.0.0", 6000)
        with pytest.raises(ValueError):
            parse_listen_spec("http:8080")

        # UDP test on ephemeral port 0
        udp_lines: list[bytes] = []
        udp_listener = NetworkListener("udp:127.0.0.1:0", udp_lines.append)
        t_udp = threading.Thread(target=udp_listener.serve_forever, daemon=True)
        t_udp.start()
        assert udp_listener.wait_ready(timeout=2.0)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.sendto(b"ERROR udp syslog line\n", ("127.0.0.1", udp_listener.bound_port))
        time.sleep(0.12)
        udp_listener.stop()
        t_udp.join(timeout=1.0)
        assert b"ERROR udp syslog line\n" in udp_lines

        # TCP test on ephemeral port 0
        tcp_lines: list[bytes] = []
        tcp_listener = NetworkListener("tcp:127.0.0.1:0", tcp_lines.append)
        t_tcp = threading.Thread(target=tcp_listener.serve_forever, daemon=True)
        t_tcp.start()
        assert tcp_listener.wait_ready(timeout=2.0)
        with socket.create_connection(("127.0.0.1", tcp_listener.bound_port), timeout=2.0) as conn:
            conn.sendall(b"WARN tcp line one\nINFO tcp line two\n")
        time.sleep(0.12)
        tcp_listener.stop()
        t_tcp.join(timeout=1.0)
        assert b"WARN tcp line one\n" in tcp_lines
        assert b"INFO tcp line two\n" in tcp_lines

    def test_web_bridge_serves_dashboard_health_and_sse(self) -> None:
        assert parse_web_spec("8765") == ("127.0.0.1", 8765)
        with pytest.raises(ValueError):
            parse_web_spec("notaport")

        bridge = WebBridgeServer("127.0.0.1:0")
        url = bridge.start()
        try:
            with urllib.request.urlopen(url, timeout=3.0) as resp:
                assert resp.status == 200
                html = resp.read().decode("utf-8")
                assert "log-sonifier" in html
                assert "EventSource" in html

            with urllib.request.urlopen(f"{url}health", timeout=3.0) as resp:
                assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}

            received: list[str] = []

            def _read_sse() -> None:
                with urllib.request.urlopen(f"{url}events", timeout=3.0) as resp:
                    for raw in resp:
                        line = raw.decode("utf-8")
                        if line.startswith("data: "):
                            received.append(line[6:].strip())
                            break

            t = threading.Thread(target=_read_sse, daemon=True)
            t.start()
            time.sleep(0.1)
            bridge.publish(
                SoundEvent("error", 220.0, 200.0, 0.4),
                line_preview="ERROR remote boom",
            )
            t.join(timeout=2.0)
            assert len(received) == 1
            parsed = json.loads(received[0])
            assert parsed["kind"] == "error"
            assert parsed["line"] == "ERROR remote boom"
        finally:
            bridge.stop()


class TestNotifierReportInitAndCompletions:
    def test_alert_notifier_dispatches_webhook_and_enforces_cooldown(self) -> None:
        now = 0.0
        sent_webhooks: list[tuple[str, dict[str, object]]] = []
        sent_desktop: list[tuple[str, str]] = []

        notifier = AlertNotifier(
            webhook_url="https://hooks.example.test/abc",
            desktop=True,
            cooldown_s=10.0,
            sender=lambda url, payload: sent_webhooks.append((url, payload)),
            desktop_sender=lambda title, msg: sent_desktop.append((title, msg)),
            clock=lambda: now,
        )
        notifier.start()
        try:
            assert notifier.notify("incident", "Incident", "Error storm!") is True
            # Within cooldown -> suppressed
            now = 2.0
            assert notifier.notify("incident", "Incident", "Still storming") is False
            # Different category -> allowed
            assert notifier.notify("idle", "Idle", "Stream stalled") is True
        finally:
            notifier.stop()

        assert len(sent_webhooks) == 2
        assert len(sent_desktop) == 2
        assert sent_webhooks[0][1]["event"] == "incident"
        assert "text" in sent_webhooks[0][1]
        assert "content" in sent_webhooks[0][1]

    def test_session_report_json_and_markdown_export(self, tmp_path: Path) -> None:
        now = 10.0
        report = SessionReport(profile="pentatonic", clock=lambda: now)
        for v in (10.0, 20.0, 30.0, 50.0, 100.0, 400.0):
            report.record_latency(v)
        report.record_anomaly()
        now = 15.0

        stats = ThrottleStats(
            total_seen=60,
            total_emitted=20,
            total_dropped=40,
            warn_seen=4,
            error_seen=3,
            incident_emitted=1,
        )

        json_path = report.write(
            tmp_path / "out.json",
            lines_read=60,
            stats=stats,
            played_events=20,
        )
        data = json.loads(json_path.read_text(encoding="utf-8"))
        assert data["profile"] == "pentatonic"
        assert data["duration_s"] == pytest.approx(5.0)
        assert data["anomalies"] == 1
        assert data["latency_ms"]["min_ms"] == 10.0
        assert data["latency_ms"]["max_ms"] == 400.0
        assert data["latency_ms"]["p95_ms"] > data["latency_ms"]["p50_ms"]

        md_path = report.write(
            tmp_path / "out.md",
            lines_read=60,
            stats=stats,
            played_events=20,
        )
        md = md_path.read_text(encoding="utf-8")
        assert "# `log-sonifier` Session Report" in md
        assert "## Latency Percentiles" in md

    def test_init_wizard_creates_loadable_toml(self, tmp_path: Path) -> None:
        out_file = tmp_path / "log-sonifier.toml"
        out_stream = io.StringIO()
        code = main(
            [
                "init",
                "--output",
                str(out_file),
                "--profile",
                "build",
                "--ignore",
                "/healthz",
                "--non-interactive",
            ],
            stdout=out_stream,
            stderr=io.StringIO(),
        )
        assert code == 0
        assert out_file.exists()

        matcher = RuleMatcher.from_toml(out_file)
        assert matcher.match("GET /healthz 200") is None
        ok = matcher.match("tests PASSED")
        assert ok is not None and ok.kind == "success" and ok.arpeggio_step_ms > 0

        # Interactive mode with scripted answers
        inter_file = tmp_path / "interactive.toml"
        run_init_wizard(
            output_path=inter_file,
            in_stream=io.StringIO("retro\ny\n/ping, /metrics\n"),
            out_stream=io.StringIO(),
        )
        inter_matcher = RuleMatcher.from_toml(inter_file)
        assert inter_matcher.match("GET /ping") is None
        assert inter_matcher.match("INFO plain line") is None  # normal omitted via y
        assert inter_matcher.match("ERROR boom") is not None

        assert "[[rules]]" in render_toml_config(profile="pentatonic")

    @pytest.mark.parametrize("shell", SUPPORTED_SHELLS)
    def test_shell_completions_cli_and_generator(self, shell: str) -> None:
        script = generate_completions(shell)
        assert "log-sonifier" in script
        assert "profile" in script

        out = io.StringIO()
        code = main(["--completions", shell], stdout=out, stderr=io.StringIO())
        assert code == 0
        assert out.getvalue() == script

    def test_cli_end_to_end_report_anomaly_and_drone(self, tmp_path: Path) -> None:
        report_file = tmp_path / "session.json"
        lines = [f"INFO GET /ok latency={15 + (i % 3)}ms\n" for i in range(20)]
        lines.append("INFO GET /slow latency=650ms\n")
        payload = "".join(lines)
        stderr = io.StringIO()

        code = main(
            [
                "--no-audio",
                "--no-auto-config",
                "--drone",
                "--report",
                str(report_file),
                "--summary",
            ],
            stdin=io.StringIO(payload),
            stdout=io.StringIO(),
            stderr=stderr,
        )
        assert code == 0
        assert report_file.exists()
        data = json.loads(report_file.read_text(encoding="utf-8"))
        assert data["lines_read"] == 21
        assert data["anomalies"] == 1
        assert "anomalies=1" in stderr.getvalue()
        assert DEFAULT_SAMPLE_RATE == 44100


class TestReplayCoalescingAndMetrics:
    def test_stack_trace_coalescer_collapses_python_and_java_frames(self) -> None:
        coalescer = StackTraceCoalescer(enabled=True)
        py_trace = [
            "Traceback (most recent call last):\n",
            '  File "app.py", line 42, in handle\n',
            "    return parse(payload)\n",
            '  File "parser.py", line 10, in parse\n',
            "    raise ValueError('bad input')\n",
            "ValueError: bad input\n",
            "INFO recovered cleanly\n",
        ]
        suppressed = [coalescer.should_suppress(line) for line in py_trace]
        # Only the first Traceback line and the subsequent INFO line trigger sound!
        assert suppressed == [False, True, True, True, True, True, False]
        assert coalescer.suppressed_frames == 5

        java_trace = [
            "java.lang.NullPointerException: boom\n",
            "\tat com.acme.Service.run(Service.java:18)\n",
            "\tat com.acme.Main.main(Main.java:7)\n",
            "Caused by: java.io.IOException: closed\n",
            "INFO next request ok\n",
        ]
        java_sup = [coalescer.should_suppress(line) for line in java_trace]
        assert java_sup == [False, True, True, True, False]

    def test_cli_coalesces_traceback_while_preserving_full_stdout(self) -> None:
        trace_payload = (
            "Traceback (most recent call last):\n"
            '  File "app.py", line 12, in main\n'
            "    run()\n"
            "RuntimeError: crash\n"
            "INFO healthy again\n"
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            ["--no-audio", "--no-auto-config", "--summary"],
            stdin=io.StringIO(trace_payload),
            stdout=stdout,
            stderr=stderr,
        )
        assert code == 0
        # Full traceback forwarded verbatim to stdout, but only 2 events matched (Traceback + INFO)
        assert stdout.getvalue() == trace_payload
        assert "lines=5 matched=2" in stderr.getvalue()

    def test_replay_log_file_scales_timestamp_deltas_and_caps_gaps(self, tmp_path: Path) -> None:
        log_file = tmp_path / "incident.log"
        log_file.write_text(
            "2026-12-18T10:00:00.000Z INFO start\n"
            "2026-12-18T10:00:01.000Z WARN warming up\n"
            "2026-12-18T11:00:01.000Z ERROR big gap later\n",
            encoding="utf-8",
        )
        assert parse_timestamp_seconds("2026-12-18T10:00:00.000Z INFO x") is not None
        assert parse_timestamp_seconds("no timestamp here") is None

        sleeps: list[float] = []
        seen: list[bytes] = []
        count = replay_log_file(
            log_file,
            seen.append,
            speed=10.0,
            max_gap_s=0.5,
            sleep_fn=sleeps.append,
        )
        assert count == 3
        assert len(seen) == 3
        # 1.0s / 10 = 0.1s, then 3600s / 10 capped to max_gap_s = 0.5s
        assert sleeps == [pytest.approx(0.1, abs=0.01), pytest.approx(0.5, abs=0.01)]

        # End-to-end CLI --replay test
        stdout = io.StringIO()
        code = main(
            [
                "--no-audio",
                "--no-auto-config",
                "--replay",
                str(log_file),
                "--speed",
                "10000",
            ],
            stdout=stdout,
            stderr=io.StringIO(),
        )
        assert code == 0
        assert "ERROR big gap later" in stdout.getvalue()

        # Windows PowerShell 5.1 `>` writes UTF-16 LE with BOM; replay must decode cleanly.
        utf16_file = tmp_path / "powershell_utf16.log"
        utf16_file.write_bytes(
            (
                "2026-12-18T10:00:00.000Z INFO hello\n"
                "2026-12-18T10:00:00.500Z ERROR boom\n"
            ).encode("utf-16")
        )
        u16_out = io.StringIO()
        u16_err = io.StringIO()
        code2 = main(
            [
                "--no-audio",
                "--no-auto-config",
                "--replay",
                str(utf16_file),
                "--speed",
                "10000",
                "--summary",
            ],
            stdout=u16_out,
            stderr=u16_err,
        )
        assert code2 == 0
        assert "\ufffd" not in u16_out.getvalue()
        assert "lines=2 matched=2" in u16_err.getvalue()
        assert "errors=1" in u16_err.getvalue()

    def test_web_bridge_prometheus_metrics_endpoint(self) -> None:
        sample = {
            "log_sonifier_lines_total": 42.0,
            "log_sonifier_errors_total": 3.0,
            "log_sonifier_last_latency_ms": 120.5,
        }
        text = format_prometheus_metrics(sample)
        assert "# TYPE log_sonifier_lines_total counter" in text
        assert "log_sonifier_errors_total 3.0" in text

        bridge = WebBridgeServer("127.0.0.1:0", metrics_provider=lambda: sample)
        url = bridge.start()
        try:
            with urllib.request.urlopen(f"{url}metrics", timeout=3.0) as resp:
                assert resp.status == 200
                body = resp.read().decode("utf-8")
                assert "log_sonifier_lines_total 42.0" in body
                assert "log_sonifier_last_latency_ms 120.5" in body
        finally:
            bridge.stop()
