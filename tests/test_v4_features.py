"""Tests for UTF-16 follow, multi-format replay timestamps, OSC, k8s/db profiles, dedup & UX."""

from __future__ import annotations

import io
import json
import socket
import struct
import sys
import time
from pathlib import Path

import pytest

from log_sonifier.cli import follow_files, main
from log_sonifier.hotkeys import handle_hotkey
from log_sonifier.osc import OSCSender, encode_osc_message, parse_osc_spec
from log_sonifier.player import AudioPlayer
from log_sonifier.replay import parse_timestamp_seconds
from log_sonifier.report import SessionReport
from log_sonifier.rules import (
    PRIORITY_ERROR,
    VALID_PROFILES,
    RuleMatcher,
    SoundEvent,
)
from log_sonifier.throttle import EventThrottler, ThrottleStats, normalize_message_signature
from log_sonifier.web import WebBridgeServer


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# ---------------------------------------------------------------------------
# 1. OSC 1.0 UDP Output
# ---------------------------------------------------------------------------


def test_encode_osc_message_framing_and_types() -> None:
    pkt = encode_osc_message("/log_sonifier/event", "error", 220.0, 10)
    assert len(pkt) % 4 == 0
    assert pkt.startswith(b"/log_sonifier/event\x00")
    assert b",sfi\x00\x00\x00\x00" in pkt
    # Verify float 220.0 and int 10 big-endian encoding
    assert struct.pack(">f", 220.0) in pkt
    assert struct.pack(">i", 10) in pkt


def test_encode_osc_message_rejects_bad_address() -> None:
    with pytest.raises(ValueError, match="start with '/'"):
        encode_osc_message("no_leading_slash", 1)


def test_parse_osc_spec() -> None:
    assert parse_osc_spec("9000") == ("127.0.0.1", 9000)
    assert parse_osc_spec("0.0.0.0:9100") == ("0.0.0.0", 9100)
    with pytest.raises(ValueError):
        parse_osc_spec("127.0.0.1:0")


def test_osc_sender_udp_loopback() -> None:
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    port = rx.getsockname()[1]

    sender = OSCSender(f"127.0.0.1:{port}")
    try:
        ev = SoundEvent("error", 220.0, 260.0, 0.45, "triangle", PRIORITY_ERROR, pan=-0.25)
        assert sender.send_event(ev) is True
        assert sender.send_error_rate(0.125) is True
        assert sender.send_latency(42.5) is True
        assert sender.sent_messages == 3

        packets = [rx.recv(1024) for _ in range(3)]
        assert packets[0].startswith(b"/log_sonifier/event\x00")
        assert packets[1].startswith(b"/log_sonifier/error_rate\x00")
        assert packets[2].startswith(b"/log_sonifier/latency\x00")
    finally:
        sender.close()
        rx.close()


# ---------------------------------------------------------------------------
# 2. Multi-format Replay Timestamps & UTF-16 Follow
# ---------------------------------------------------------------------------


def test_parse_timestamp_seconds_supports_clf_syslog_and_epoch() -> None:
    clf = parse_timestamp_seconds('127.0.0.1 - - [18/Dec/2026:12:22:19 +0000] "GET / 200"')
    clf2 = parse_timestamp_seconds('127.0.0.1 - - [18/Dec/2026:12:22:24 +0000] "GET / 200"')
    assert clf is not None and clf2 is not None
    assert clf2 - clf == pytest.approx(5.0, abs=0.01)

    sys1 = parse_timestamp_seconds("Dec 18 12:22:19 host app[1]: INFO started")
    sys2 = parse_timestamp_seconds("Dec 18 12:22:22 host app[1]: WARN retry")
    assert sys1 is not None and sys2 is not None
    assert sys2 - sys1 == pytest.approx(3.0, abs=0.01)

    ep_sec = parse_timestamp_seconds('{"ts": 1766060539.5, "level": "info"}')
    ep_ms = parse_timestamp_seconds('{"timestamp": 1766060542500, "level": "warn"}')
    assert ep_sec is not None and ep_ms is not None
    assert ep_ms - ep_sec == pytest.approx(3.0, abs=0.01)


def test_follow_handles_utf16_bom_powershell_file(tmp_path: Path) -> None:
    log_file = tmp_path / "ps_app.log"
    content = (
        "2026-12-18T12:00:00Z INFO startup ok latency=12ms\n"
        "2026-12-18T12:00:01Z WARN slow query duration=420ms\n"
        "2026-12-18T12:00:02Z ERROR database connection refused\n"
    )
    log_file.write_bytes(content.encode("utf-16"))

    out = io.StringIO()
    matcher = RuleMatcher(profile="ambient")
    throttler = EventThrottler(max_events_per_sec=20.0)
    player = AudioPlayer(enable_audio=False)
    player.start()

    polls = 0

    def _stop() -> bool:
        nonlocal polls
        polls += 1
        return polls > 4

    try:
        count = follow_files(
            [log_file],
            out_stream=out,
            matcher=matcher,
            throttler=throttler,
            player=player,
            from_start=True,
            poll_interval_s=0.01,
            stop_predicate=_stop,
        )
    finally:
        player.stop(drain=True)

    assert count == 3
    assert "\ufffd" not in out.getvalue()
    assert throttler.stats.total_seen == 3
    assert throttler.stats.warn_seen == 1
    assert throttler.stats.error_seen == 1


# ---------------------------------------------------------------------------
# 3. Domain Profiles (k8s, database) & Runtime Profile Cycling
# ---------------------------------------------------------------------------


def test_k8s_and_database_profiles() -> None:
    assert "k8s" in VALID_PROFILES
    assert "database" in VALID_PROFILES

    k8s = RuleMatcher(profile="k8s")
    ev_oom = k8s.match("pod/api-0 OOMKilled exit_code=137")
    ev_probe = k8s.match("Readiness Probe failed for pod/api-0")
    ev_ready = k8s.match("Started container api-server")
    assert ev_oom is not None and ev_oom.kind == "error"
    assert ev_probe is not None and ev_probe.kind == "warn"
    assert ev_ready is not None and ev_ready.kind == "success"
    assert ev_ready.arpeggio_step_ms > 0

    db = RuleMatcher(profile="database")
    ev_deadlock = db.match("PG: DEADLOCK detected while updating orders")
    ev_slow = db.match("slow query duration=850ms table=events")
    ev_ckpt = db.match("checkpoint complete: wrote 512 buffers")
    assert ev_deadlock is not None and ev_deadlock.kind == "error"
    assert ev_slow is not None and ev_slow.kind == "warn"
    assert ev_ckpt is not None and ev_ckpt.kind == "success"


def test_rule_matcher_cycle_profile_and_match_with_reason() -> None:
    matcher = RuleMatcher(profile="ambient", ignore_patterns=[r"/healthz"])
    assert matcher.profile_name == "ambient"

    ev, reason = matcher.match_with_reason("\ufeffERROR disk failure")
    assert ev is not None and ev.kind == "error"
    assert "rule:" in reason

    ev_ign, reason_ign = matcher.match_with_reason("INFO GET /healthz 200 OK")
    assert ev_ign is None
    assert "ignored(cli:" in reason_ign

    nxt = matcher.cycle_profile()
    assert nxt == "minimal"
    assert matcher.profile_name == "minimal"


# ---------------------------------------------------------------------------
# 4. Smart Error Deduplication & Novelty Boost
# ---------------------------------------------------------------------------


def test_error_deduplication_boosts_novel_error_signatures() -> None:
    clock = _FakeClock()
    throttler = EventThrottler(
        error_min_interval_s=0.1,
        error_dedup_window_s=2.0,
        error_escalation_threshold=10,
        clock=clock,
    )
    err_ev = SoundEvent("error", 220.0, 200.0, 0.45, "triangle", PRIORITY_ERROR)

    sig_a = normalize_message_signature(
        "2026-12-18T12:00:01Z ERROR db connection refused id=101"
    )
    sig_a_same = normalize_message_signature(
        "2026-12-18T12:00:02Z ERROR db connection refused id=999"
    )
    sig_b = normalize_message_signature(
        "2026-12-18T12:00:02Z ERROR OutOfMemoryError heap exhausted"
    )
    assert sig_a == sig_a_same
    assert sig_a != sig_b

    # First occurrence of sig_a plays at full gain.
    out1 = throttler.process(err_ev, signature=sig_a)
    assert out1 is not None and out1.gain == pytest.approx(0.45)

    # Identical sig_a 0.15s later is held because repeat interval is 2.5 * 0.1 = 0.25s.
    clock.advance(0.15)
    assert throttler.process(err_ev, signature=sig_a_same) is None

    # Brand-new error signature sig_b arrives 0.01s later and bypasses repeat hold!
    clock.advance(0.01)
    out_novel = throttler.process(err_ev, signature=sig_b)
    assert out_novel is not None
    assert throttler.stats.unique_errors == 2

    # Repeated sig_a after 0.30s is permitted but gently attenuated (0.75x).
    clock.advance(0.30)
    out_repeat = throttler.process(err_ev, signature=sig_a_same)
    assert out_repeat is not None and out_repeat.gain < err_ev.gain


# ---------------------------------------------------------------------------
# 5. Enriched Session Report (Top Errors/Warnings + Error Timeline)
# ---------------------------------------------------------------------------


def test_session_report_includes_top_signatures_and_timeline(tmp_path: Path) -> None:
    clock = _FakeClock()
    report = SessionReport(profile="pentatonic", clock=clock)
    report.record_signature("error", "2026-12-18T12:00:01Z ERROR db timeout host=1")
    report.record_signature("error", "2026-12-18T12:00:02Z ERROR db timeout host=2")
    report.record_signature("error", "2026-12-18T12:00:03Z ERROR NullPointerException")
    report.record_signature("warn", "2026-12-18T12:00:03Z WARN slow query 480ms")
    clock.advance(2.0)

    stats = ThrottleStats(total_seen=4, error_seen=3, warn_seen=1, unique_errors=2)
    md_path = report.write(tmp_path / "r.md", lines_read=10, stats=stats, played_events=4)
    json_path = report.write(tmp_path / "r.json", lines_read=10, stats=stats, played_events=4)

    md_text = md_path.read_text(encoding="utf-8")
    assert "## Top Error Signatures" in md_text
    assert "## Top Warning Signatures" in md_text
    assert "Error Density" in md_text

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["top_errors"][0]["count"] == 2
    assert len(data["top_warnings"]) == 1
    assert isinstance(data["error_timeline"], list) and len(data["error_timeline"]) >= 1


# ---------------------------------------------------------------------------
# 6. Player: Live Drone Toggle & Healthy Heartbeat
# ---------------------------------------------------------------------------


def test_player_toggle_drone_and_heartbeat() -> None:
    player = AudioPlayer(enable_audio=False, drone=False, heartbeat_s=0.04)
    assert player.drone is None
    assert player.toggle_drone() is True
    assert player.drone is not None and player.mixer.drone is player.drone
    assert player.toggle_drone() is False
    assert player.drone is None and player.mixer.drone is None

    player.start()
    try:
        player.set_error_rate(0.0)
        player.notify_activity()
        time.sleep(0.18)
        assert player.heartbeats_emitted >= 1
    finally:
        player.stop(drain=True)


def test_hotkeys_support_drone_and_profile_cycle() -> None:
    events: list[str] = []
    assert (
        handle_hotkey(
            "d",
            toggle_mute=lambda: False,
            adjust_volume=lambda _d: 0.6,
            toggle_normal=lambda: False,
            play_test=lambda: None,
            toggle_drone=lambda: (events.append("drone") or True),
            cycle_profile=lambda: (events.append("profile") or "k8s"),
        )
        == "toggle_drone"
    )
    assert (
        handle_hotkey(
            "p",
            toggle_mute=lambda: False,
            adjust_volume=lambda _d: 0.6,
            toggle_normal=lambda: False,
            play_test=lambda: None,
            toggle_drone=lambda: True,
            cycle_profile=lambda: (events.append("profile") or "k8s"),
        )
        == "cycle_profile"
    )
    assert events == ["drone", "profile"]


# ---------------------------------------------------------------------------
# 7. CLI: `check`, `--explain`, `run` Exit Chime, `--osc`, Upgraded Web UI
# ---------------------------------------------------------------------------


def test_cli_check_subcommand_valid_and_invalid(tmp_path: Path) -> None:
    good = tmp_path / "good.toml"
    good.write_text(
        '[[rules]]\nname = "err"\npattern = "ERROR"\nkind = "error"\n'
        "pitch_hz = 220.0\nduration_ms = 200.0\ngain = 0.4\n",
        encoding="utf-8",
    )
    out = io.StringIO()
    err = io.StringIO()
    assert main(["check", str(good)], stdout=out, stderr=err) == 0
    assert "OK:" in out.getvalue()

    bad = tmp_path / "bad.toml"
    bad.write_text("[[rules]]\nname = 'broken'\n", encoding="utf-8")
    out2 = io.StringIO()
    err2 = io.StringIO()
    assert main(["check", str(bad)], stdout=out2, stderr=err2) == 2
    assert "Invalid config" in err2.getvalue()


def test_cli_explain_and_osc_loopback() -> None:
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(1.0)
    port = rx.getsockname()[1]

    sample = (
        "INFO ok latency=15ms\n"
        "INFO GET /healthz 200\n"
        "ERROR failure\n"
    )
    out = io.StringIO()
    err = io.StringIO()
    try:
        rc = main(
            [
                "--no-audio",
                "--no-auto-config",
                "--ignore",
                "/healthz",
                "--explain",
                "--osc",
                f"127.0.0.1:{port}",
            ],
            stdin=io.StringIO(sample),
            stdout=out,
            stderr=err,
        )
        assert rc == 0
        assert out.getvalue() == sample
        assert "[explain] status=PLAYED" in err.getvalue()
        assert "[explain] status=SKIPPED reason=ignored(cli:/healthz)" in err.getvalue()
        pkt = rx.recv(1024)
        assert pkt.startswith(b"/log_sonifier/")
    finally:
        rx.close()


def test_cli_run_exit_chime_recorded_to_wav(tmp_path: Path) -> None:
    wav_ok = tmp_path / "ok.wav"
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        [
            "--no-audio",
            "--no-auto-config",
            "--mute-normal",
            "--record",
            str(wav_ok),
            "run",
            "--",
            sys.executable,
            "-c",
            "print('INFO all quiet')",
        ],
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert wav_ok.is_file() and wav_ok.stat().st_size > 1000

    # With --no-exit-chime and --mute-normal on a single normal line, WAV has only header.
    wav_muted = tmp_path / "muted.wav"
    rc2 = main(
        [
            "--no-audio",
            "--no-auto-config",
            "--mute-normal",
            "--no-exit-chime",
            "--record",
            str(wav_muted),
            "run",
            "--",
            sys.executable,
            "-c",
            "print('INFO all quiet')",
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert rc2 == 0
    assert wav_muted.stat().st_size < wav_ok.stat().st_size


def test_web_bridge_dashboard_has_upgraded_controls_and_error_rate() -> None:
    import urllib.request

    bridge = WebBridgeServer("127.0.0.1:0")
    url = bridge.start()
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            html = resp.read().decode("utf-8")
        assert "volSlider" in html
        assert "droneBtn" in html
        assert "viewBtn" in html
        assert "connBadge" in html
        assert "testBtn" in html

        sub = bridge._register()
        bridge.publish(
            SoundEvent("error", 220.0, 200.0, 0.4, "triangle", PRIORITY_ERROR),
            line_preview="ERROR boom",
            error_rate=0.1234,
        )
        payload = json.loads(sub.get(timeout=1.0) or "{}")
        assert payload["error_rate"] == pytest.approx(0.1234)
        bridge._unregister(sub)
    finally:
        bridge.stop()


# ---------------------------------------------------------------------------
# 8. Full-Screen Rich TUI Console, Scale Cycling & Animated Demo SVG
# ---------------------------------------------------------------------------


def test_tui_helpers_and_layout_rendering() -> None:
    from rich.console import Console

    from log_sonifier.tui import (
        TuiConsole,
        TuiSnapshot,
        build_tui_layout,
        render_level_bar,
        render_pan_meter,
    )

    assert render_level_bar(0.5, width=10) == "█████░░░░░"
    assert render_pan_meter(0.0, width=5) == "L ──●── R"
    assert render_pan_meter(-1.0, width=5) == "L ●──── R"
    assert render_pan_meter(1.0, width=5) == "L ────● R"

    snap = TuiSnapshot(
        profile="pentatonic",
        audio_mode="LIVE+DRONE",
        scale="pentatonic",
        volume=0.6,
        muted=False,
        drone_on=True,
        drone_tension=0.4,
        normal_muted=False,
        reverb=0.2,
        lines_read=42,
        rate_lps=6.0,
        stats=ThrottleStats(total_seen=42, warn_seen=3, error_seen=1),
        played_events=18,
        anomalies=1,
        last_metric_ms=240.0,
        last_pitch_hz=523.25,
        last_pan=0.25,
        last_kind="warn",
        history=(1, 3, 6, 4),
        recent_lines=(
            ("normal", 523.25, "INFO GET /health 200 OK"),
            ("error", 220.0, "ERROR db refused"),
        ),
    )
    buf = io.StringIO()
    Console(file=buf, width=100, height=30, force_terminal=False).print(build_tui_layout(snap))
    rendered = buf.getvalue()
    assert "Acoustic Mixer" in rendered
    assert "Live Log Stream" in rendered
    assert "pentatonic" in rendered
    assert "ERROR db refused" in rendered

    err = io.StringIO()
    tui = TuiConsole(err, profile="ambient", audio_mode="SILENT")
    tui.start()
    tui.push_line("INFO hello\n", kind="normal", pitch_hz=523.25, pan=0.0)
    tui.update(
        profile="ambient",
        audio_mode="SILENT",
        scale="none",
        volume=0.6,
        muted=False,
        drone_on=False,
        drone_tension=0.0,
        normal_muted=False,
        reverb=0.2,
        lines_read=1,
        rate_lps=1.0,
        stats=ThrottleStats(total_seen=1),
        played_events=1,
        force=True,
    )
    tui.stop()
    assert "Acoustic Mixer" in err.getvalue()


def test_player_cycle_scale_and_hotkey_s() -> None:
    player = AudioPlayer(enable_audio=False, scale="none")
    assert player.cycle_scale() == "pentatonic"
    assert player.cycle_scale() == "minor"
    assert player.cycle_scale() == "chromatic"
    assert player.cycle_scale() == "none"

    action = handle_hotkey(
        "s",
        toggle_mute=player.toggle_mute,
        adjust_volume=player.adjust_volume,
        toggle_normal=lambda: False,
        play_test=lambda: None,
        cycle_scale=player.cycle_scale,
    )
    assert action == "cycle_scale"
    assert player.scale == "pentatonic"


def test_cli_tui_preserves_piped_stdout() -> None:
    sample = "INFO first line latency=15ms\nERROR boom\n"
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        ["--tui", "--hold", "--no-audio", "--no-auto-config", "--profile", "pentatonic"],
        stdin=io.StringIO(sample),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert out.getvalue() == sample
    assert "Acoustic Mixer" in err.getvalue()
    assert "[log-sonifier] lines=2" in err.getvalue()


def test_demo_svg_asset_is_valid() -> None:
    svg_path = Path(__file__).resolve().parents[1] / "docs" / "assets" / "demo.svg"
    assert svg_path.is_file()
    content = svg_path.read_text(encoding="utf-8")
    assert "<svg " in content
    assert "<path d=\"M " in content

