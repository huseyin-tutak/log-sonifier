"""Unit tests for priority-aware rate limiting in log_sonifier.throttle."""

from __future__ import annotations

import pytest

from log_sonifier.rules import (
    PRIORITY_ERROR,
    PRIORITY_INCIDENT,
    PRIORITY_NORMAL,
    PRIORITY_WARN,
    SoundEvent,
)
from log_sonifier.throttle import EventThrottler


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


def _normal_event() -> SoundEvent:
    return SoundEvent("normal", 523.25, 35.0, 0.12, priority=PRIORITY_NORMAL)


def _warn_event() -> SoundEvent:
    return SoundEvent("warn", 293.66, 130.0, 0.28, priority=PRIORITY_WARN)


def _error_event() -> SoundEvent:
    return SoundEvent(
        "error",
        220.0,
        260.0,
        0.45,
        waveform="triangle",
        priority=PRIORITY_ERROR,
        chord_pitches_hz=(261.63, 329.63),
    )


class TestEventThrottler:
    def test_heavy_200_lps_flood_is_capped_to_rate_limit(self) -> None:
        clock = _FakeClock()
        throttler = EventThrottler(
            max_events_per_sec=8.0,
            burst=2.0,
            clock=clock,
        )

        # Simulate 200 normal log lines over 1.0 second (5 ms apart).
        emitted = 0
        for _ in range(200):
            if throttler.process(_normal_event()) is not None:
                emitted += 1
            clock.advance(0.005)

        # Initial burst (2) + 1s refill (8) => strictly bounded around <= 10.
        assert 8 <= emitted <= 10
        assert throttler.stats.total_seen == 200
        assert throttler.stats.total_emitted == emitted
        assert throttler.stats.total_dropped == 200 - emitted

    def test_error_preempts_exhausted_normal_token_bucket(self) -> None:
        clock = _FakeClock()
        throttler = EventThrottler(
            max_events_per_sec=5.0,
            burst=1.0,
            error_cooldown_s=0.2,
            clock=clock,
        )

        # Exhaust bucket with normal flood (100 lines in 10ms).
        for _ in range(100):
            throttler.process(_normal_event())
            clock.advance(0.0001)

        # Next normal line must be dropped.
        assert throttler.process(_normal_event()) is None

        # An ERROR event arriving immediately MUST override/preempt the empty bucket.
        err = throttler.process(_error_event())
        assert err is not None
        assert err.kind == "error"
        assert throttler.stats.error_emitted == 1

        # Immediately after the error chord, normal ticks are briefly suppressed.
        clock.advance(0.05)
        assert throttler.process(_normal_event()) is None

    def test_error_storm_still_respects_error_min_interval(self) -> None:
        clock = _FakeClock()
        throttler = EventThrottler(
            max_events_per_sec=5.0,
            error_min_interval_s=0.1,
            clock=clock,
        )

        # 50 errors in 50 ms -> only 1 should pass.
        emitted = 0
        for _ in range(50):
            if throttler.process(_error_event()) is not None:
                emitted += 1
            clock.advance(0.001)

        assert emitted == 1

        # After error_min_interval_s elapses, the next error passes.
        clock.advance(0.1)
        assert throttler.process(_error_event()) is not None

    def test_high_line_rate_applies_subtle_tempo_boost_to_normal_events(self) -> None:
        clock = _FakeClock()
        throttler = EventThrottler(
            max_events_per_sec=10.0,
            burst=2.0,
            tempo_boost=True,
            clock=clock,
        )

        base = _normal_event()
        calm_out = throttler.process(base)
        assert calm_out is not None
        assert calm_out.pitch_hz == base.pitch_hz
        assert calm_out.duration_ms == base.duration_ms

        # Push 200 lines within 0.5s to ramp up sliding-window line rate.
        modulated_events: list[SoundEvent] = []
        for _ in range(200):
            clock.advance(0.0025)
            out = throttler.process(base)
            if out is not None:
                modulated_events.append(out)

        assert modulated_events
        last = modulated_events[-1]
        assert last.pitch_hz > base.pitch_hz
        assert last.duration_ms < base.duration_ms
        assert last.gain <= base.gain

    def test_tempo_boost_disabled_keeps_normal_event_unchanged(self) -> None:
        clock = _FakeClock()
        throttler = EventThrottler(
            max_events_per_sec=10.0,
            burst=2.0,
            tempo_boost=False,
            clock=clock,
        )

        base = _normal_event()
        for _ in range(150):
            clock.advance(0.002)
            out = throttler.process(base)
            if out is not None:
                assert out == base

    def test_warn_events_counted_accurately(self) -> None:
        clock = _FakeClock()
        throttler = EventThrottler(max_events_per_sec=5.0, burst=2.0, clock=clock)

        assert throttler.process(_warn_event()) is not None
        assert throttler.stats.warn_seen == 1
        assert throttler.stats.warn_emitted == 1

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_events_per_sec": 0.0},
            {"max_events_per_sec": -5.0},
            {"burst": 0.5},
            {"error_min_interval_s": -0.1},
            {"error_cooldown_s": -0.1},
            {"rate_window_s": 0.0},
        ],
    )
    def test_invalid_config_raises(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            EventThrottler(**kwargs)  # type: ignore[arg-type]

    def test_error_storm_escalates_to_incident_chord(self) -> None:
        clock = _FakeClock()
        throttler = EventThrottler(
            max_events_per_sec=5.0,
            error_min_interval_s=0.1,
            error_escalation_threshold=4,
            error_escalation_window_s=2.0,
            clock=clock,
        )

        emitted: list[SoundEvent] = []
        for _ in range(5):
            out = throttler.process(_error_event())
            if out is not None:
                emitted.append(out)
            clock.advance(0.15)

        assert emitted[0].kind == "error"
        assert emitted[-1].kind == "incident"
        assert emitted[-1].priority == PRIORITY_INCIDENT
        assert emitted[-1].pitch_hz < _error_event().pitch_hz
        assert throttler.stats.incident_emitted >= 1

    def test_rate_history_tracks_per_second_buckets(self) -> None:
        clock = _FakeClock(start=10.0)
        throttler = EventThrottler(max_events_per_sec=10.0, clock=clock)
        for _ in range(3):
            throttler.process(_normal_event())
        clock.advance(1.0)
        for _ in range(7):
            throttler.process(_normal_event())

        hist = throttler.rate_history(buckets=3)
        assert hist == [0, 3, 7]
