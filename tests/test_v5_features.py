"""Tests for v1.2.0 acoustic timbres, recovery melody, TUI VU/filter/pause, docker/k8s & docs."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from log_sonifier.cli import _split_run_command, main
from log_sonifier.hotkeys import handle_hotkey
from log_sonifier.player import AudioMixer, AudioPlayer
from log_sonifier.rules import PRIORITY_ERROR, PRIORITY_NORMAL, SoundEvent
from log_sonifier.synth import (
    VALID_TIMBRES,
    generate_fm_bell,
    generate_karplus_strong,
    generate_marimba_tone,
    synthesize_event,
)
from log_sonifier.throttle import EventThrottler, ThrottleStats
from log_sonifier.tui import TuiConsole, TuiSnapshot, build_tui_layout


class _FakeClock:
    def __init__(self, start: float = 50.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# ---------------------------------------------------------------------------
# 1. Procedural Instrument Timbres (FM Glass Bell, Marimba, Karplus-Strong)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("timbre", VALID_TIMBRES)
def test_all_instrument_timbres_bounded_and_non_silent(timbre: str) -> None:
    ev = SoundEvent("normal", 440.0, 90.0, 0.35, "sine", PRIORITY_NORMAL)
    buf = synthesize_event(ev, timbre=timbre, sample_rate=22050)  # type: ignore[arg-type]
    assert buf.dtype == np.float32
    assert buf.size > 0
    assert float(np.max(np.abs(buf))) <= 1.0
    assert float(np.max(np.abs(buf))) > 0.01


def test_instrument_oscillators_are_distinct_and_deterministic() -> None:
    bell = generate_fm_bell(523.25, 100.0, sample_rate=22050)
    marimba = generate_marimba_tone(523.25, 100.0, sample_rate=22050)
    kalimba1 = generate_karplus_strong(523.25, 100.0, sample_rate=22050)
    kalimba2 = generate_karplus_strong(523.25, 100.0, sample_rate=22050)

    assert np.array_equal(kalimba1, kalimba2)
    assert not np.allclose(bell, marimba)
    assert not np.allclose(marimba, kalimba1)
    for arr in (bell, marimba, kalimba1):
        assert float(np.max(np.abs(arr))) <= 1.0


# ---------------------------------------------------------------------------
# 2. Post-Incident Recovery / All-Clear Melody
# ---------------------------------------------------------------------------


def test_throttler_emits_recovery_melody_after_quiet_period() -> None:
    clock = _FakeClock()
    throttler = EventThrottler(
        error_min_interval_s=0.05,
        error_escalation_threshold=3,
        error_escalation_window_s=2.0,
        recovery_quiet_s=5.0,
        clock=clock,
    )
    err_ev = SoundEvent("error", 220.0, 200.0, 0.45, "triangle", PRIORITY_ERROR)
    ok_ev = SoundEvent("normal", 523.25, 35.0, 0.12, "sine", PRIORITY_NORMAL)

    # Trigger an incident (3 errors within 2s).
    for _ in range(3):
        clock.advance(0.1)
        out = throttler.process(err_ev)
    assert out is not None and out.kind == "incident"

    # Healthy event after only 2s -> still too early for recovery.
    clock.advance(2.0)
    out_early = throttler.process(ok_ev)
    assert out_early is not None and out_early.kind == "normal"
    assert throttler.stats.recovery_emitted == 0

    # Healthy event after 5.1s quiet -> emits ascending recovery melody once!
    clock.advance(3.5)
    out_rec = throttler.process(ok_ev)
    assert out_rec is not None and out_rec.kind == "recovery"
    assert out_rec.arpeggio_step_ms > 0
    assert throttler.stats.recovery_emitted == 1

    # Subsequent healthy event returns to normal (does not repeat recovery).
    clock.advance(1.0)
    out_after = throttler.process(ok_ev)
    assert out_after is not None and out_after.kind == "normal"


# ---------------------------------------------------------------------------
# 3. Live Stereo VU Meter & Timbre Cycling
# ---------------------------------------------------------------------------


def test_mixer_vu_levels_reflect_stereo_panning() -> None:
    mixer = AudioMixer(channels=2)
    tone = generate_marimba_tone(440.0, 60.0, sample_rate=22050)
    mixer.add(tone, priority=1, pan=-1.0)  # Hard left
    mixer.read(512)
    vu_l, vu_r = mixer.vu_levels
    assert vu_l > 0.1
    assert vu_r < 0.01


def test_player_cycle_timbre() -> None:
    player = AudioPlayer(enable_audio=False, timbre="synth")
    assert player.cycle_timbre() == "marimba"
    assert player.cycle_timbre() == "glass"
    assert player.cycle_timbre() == "kalimba"
    assert player.cycle_timbre() == "synth"


# ---------------------------------------------------------------------------
# 4. TUI Filter, Pause, VU Bars & Hotkeys (i, f, Space)
# ---------------------------------------------------------------------------


def test_tui_filter_pause_vu_and_hotkeys() -> None:
    from rich.console import Console

    err = io.StringIO()
    tui = TuiConsole(err, profile="pentatonic", audio_mode="LIVE", timbre="kalimba")
    tui.start()
    tui.push_line("INFO ok\n", kind="normal", pitch_hz=523.0)
    tui.push_line("WARN slow\n", kind="warn", pitch_hz=392.0)
    tui.push_line("ERROR boom\n", kind="error", pitch_hz=220.0)

    assert tui.filter_mode == "all"
    assert tui.cycle_filter() == "warn+"
    assert tui.cycle_filter() == "error"
    assert tui.toggle_pause() is True

    # New normal line pushed while paused must not alter frozen view.
    tui.push_line("INFO while paused\n", kind="normal", pitch_hz=523.0)
    tui.update(
        profile="pentatonic",
        audio_mode="LIVE",
        scale="pentatonic",
        timbre="kalimba",
        volume=0.6,
        muted=False,
        drone_on=False,
        drone_tension=0.0,
        normal_muted=False,
        reverb=0.2,
        lines_read=4,
        rate_lps=4.0,
        stats=ThrottleStats(total_seen=4, warn_seen=1, error_seen=1),
        played_events=3,
        vu_levels=(0.5, 0.25),
        force=True,
    )
    tui.stop()
    rendered = err.getvalue()
    assert "kalimba" in rendered
    assert "VU Left" in rendered
    assert "[PAUSED]" in rendered
    assert "ERROR boom" in rendered

    # Verify build_tui_layout handles recovery & VU cleanly
    snap = TuiSnapshot(
        profile="k8s",
        audio_mode="LIVE",
        scale="pentatonic",
        timbre="glass",
        volume=0.8,
        muted=False,
        drone_on=True,
        drone_tension=0.2,
        normal_muted=False,
        reverb=0.2,
        lines_read=10,
        rate_lps=2.0,
        stats=ThrottleStats(total_seen=10),
        played_events=5,
        vu_left=0.9,
        vu_right=0.4,
        filter_mode="warn+",
        paused=False,
    )
    buf = io.StringIO()
    Console(file=buf, width=100, height=30, force_terminal=False).print(build_tui_layout(snap))
    assert "glass / pentatonic" in buf.getvalue()

    # Verify i / f / Space hotkeys
    actions: list[str] = []
    for k, expected in (("i", "cycle_timbre"), ("f", "cycle_filter"), (" ", "toggle_pause")):
        act = handle_hotkey(
            k,
            toggle_mute=lambda: False,
            adjust_volume=lambda _d: 0.6,
            toggle_normal=lambda: False,
            play_test=lambda: None,
            cycle_timbre=lambda: (actions.append("i") or "marimba"),
            cycle_filter=lambda: (actions.append("f") or "warn+"),
            toggle_pause=lambda: (actions.append(" ") or True),
        )
        assert act == expected
    assert actions == ["i", "f", " "]


# ---------------------------------------------------------------------------
# 5. Docker / K8s Shortcuts, CLI Timbre, Live Playground & Dockerfile
# ---------------------------------------------------------------------------


def test_docker_and_k8s_shortcuts_expansion() -> None:
    cli_d, cmd_d = _split_run_command(["--timbre", "kalimba", "docker", "my-api", "--tail", "20"])
    assert cli_d == ["--timbre", "kalimba"]
    assert cmd_d == ["docker", "logs", "-f", "my-api", "--tail", "20"]

    cli_k, cmd_k = _split_run_command(["--tui", "k8s", "pod/api-0", "-n", "prod"])
    assert "--profile" in cli_k and "k8s" in cli_k
    assert cmd_k == ["kubectl", "logs", "-f", "pod/api-0", "-n", "prod"]


def test_cli_accepts_timbre_and_recovery_quiet() -> None:
    out = io.StringIO()
    err = io.StringIO()
    rc = main(
        [
            "--timbre",
            "kalimba",
            "--recovery-quiet",
            "5",
            "--no-audio",
            "--no-auto-config",
            "--summary",
        ],
        stdin=io.StringIO("INFO ok latency=10ms\n"),
        stdout=out,
        stderr=err,
    )
    assert rc == 0
    assert out.getvalue() == "INFO ok latency=10ms\n"


def test_playground_and_dockerfile_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    playground = root / "docs" / "index.html"
    dockerfile = root / "Dockerfile"
    assert playground.is_file()
    html = playground.read_text(encoding="utf-8")
    assert "AudioContext" in html and "kalimba" in html and "Start Live Stream" in html
    assert dockerfile.is_file()
    assert 'ENTRYPOINT ["log-sonifier"]' in dockerfile.read_text(encoding="utf-8")
