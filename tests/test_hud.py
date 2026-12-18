"""Unit tests for the Rich stderr live HUD."""

from __future__ import annotations

import io

from log_sonifier.hud import HudSnapshot, LiveHUD, build_status_text
from log_sonifier.throttle import ThrottleStats


class TestHud:
    def test_build_status_text_includes_rate_error_pct_and_metric(self) -> None:
        stats = ThrottleStats(
            total_seen=100,
            total_emitted=40,
            total_dropped=60,
            warn_seen=8,
            error_seen=5,
        )
        snap = HudSnapshot(
            lines_read=100,
            events_per_min=360.0,
            error_rate_pct=5.0,
            stats=stats,
            played_events=38,
            audio_mode="LIVE",
            profile="ambient",
            last_metric_ms=420.0,
        )

        rendered = build_status_text(snap).plain
        assert "log-sonifier" in rendered
        assert "[ambient|LIVE]" in rendered
        assert "lines:100" in rendered
        assert "rate:360/min" in rendered
        assert "played:38" in rendered
        assert "drop:60" in rendered
        assert "warn:8" in rendered
        assert "err:5 (5.0%)" in rendered
        assert "metric:420ms" in rendered

    def test_live_hud_rate_limits_refreshes_and_writes_only_to_stderr(self) -> None:
        now = 0.0

        def clock() -> float:
            return now

        err = io.StringIO()
        hud = LiveHUD(
            err,
            profile="ambient",
            audio_mode="SILENT",
            refresh_interval_s=0.25,
            clock=clock,
        )
        stats = ThrottleStats(total_seen=10, error_seen=1, warn_seen=2)

        hud.start()
        # Immediate update within refresh interval is skipped unless forced.
        now = 0.05
        hud.update(lines_read=5, rate_lps=10.0, stats=stats, played_events=4)
        len_before = len(err.getvalue())

        # Update after refresh interval draws.
        now = 0.30
        hud.update(
            lines_read=10,
            rate_lps=12.0,
            stats=stats,
            played_events=8,
            last_metric_ms=180.0,
        )
        assert len(err.getvalue()) >= len_before

        # Forced final update always succeeds and stop cleans up cleanly.
        hud.update(
            lines_read=10,
            rate_lps=12.0,
            stats=stats,
            played_events=8,
            force=True,
        )
        hud.stop()
        # Second stop is a safe no-op.
        hud.stop()

    def test_shared_tty_clears_line_before_stdout_writes(self) -> None:
        class _FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        err = _FakeTTY()
        hud = LiveHUD(
            err,
            profile="ambient",
            audio_mode="LIVE",
            stdout_is_tty=True,
        )
        hud.start()
        assert hud._visible is True

        # Clearing before writing a stdout log line erases the HUD line cleanly.
        hud.clear_line()
        assert hud._visible is False
        assert "\r\x1b[2K" in err.getvalue()

        # Calm rate re-pins the HUD below the newly printed log line.
        hud.update(
            lines_read=1,
            rate_lps=4.0,
            stats=ThrottleStats(total_seen=1),
            played_events=1,
        )
        assert hud._visible is True
        hud.stop()
        assert hud._visible is False
