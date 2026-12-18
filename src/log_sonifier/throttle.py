"""Priority-aware rate limiting and adaptive tempo control for log sound events."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from log_sonifier.rules import PRIORITY_ERROR, PRIORITY_NORMAL, SoundEvent


@dataclass(slots=True)
class ThrottleStats:
    """Runtime counters exposed by :class:`EventThrottler`."""

    total_seen: int = 0
    total_emitted: int = 0
    total_dropped: int = 0
    error_seen: int = 0
    error_emitted: int = 0
    warn_seen: int = 0
    warn_emitted: int = 0


class EventThrottler:
    """Token-bucket rate limiter with ERROR preemption and high-rate tempo scaling.

    Under dense log bursts (e.g. 200-1000 lines/s), normal and warning events are
    rate-limited to ``max_events_per_sec`` to prevent acoustic clutter, while high-priority
    events (``priority >= PRIORITY_ERROR``) bypass normal token exhaustion so critical
    alerts are still heard immediately.
    """

    def __init__(
        self,
        *,
        max_events_per_sec: float = 8.0,
        burst: float | None = None,
        error_min_interval_s: float = 0.08,
        error_cooldown_s: float = 0.15,
        tempo_boost: bool = True,
        rate_window_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_events_per_sec <= 0:
            raise ValueError(
                f"max_events_per_sec must be positive, got {max_events_per_sec}"
            )
        if error_min_interval_s < 0:
            raise ValueError(
                f"error_min_interval_s must be non-negative, got {error_min_interval_s}"
            )
        if error_cooldown_s < 0:
            raise ValueError(
                f"error_cooldown_s must be non-negative, got {error_cooldown_s}"
            )
        if rate_window_s <= 0:
            raise ValueError(f"rate_window_s must be positive, got {rate_window_s}")

        self.max_events_per_sec = float(max_events_per_sec)
        self.capacity = (
            float(burst)
            if burst is not None
            else max(1.0, min(self.max_events_per_sec, 2.0))
        )
        if self.capacity < 1.0:
            raise ValueError(f"burst must be at least 1.0, got {self.capacity}")

        self.error_min_interval_s = float(error_min_interval_s)
        self.error_cooldown_s = float(error_cooldown_s)
        self.tempo_boost = tempo_boost
        self.rate_window_s = float(rate_window_s)
        self._clock = clock

        self._tokens: float = self.capacity
        self._last_refill: float | None = None
        self._last_error_emit: float | None = None
        self._recent_arrivals: deque[float] = deque()
        self.stats = ThrottleStats()

    def _refill(self, now: float) -> None:
        if self._last_refill is None:
            self._last_refill = now
            return
        elapsed = max(0.0, now - self._last_refill)
        self._last_refill = now
        self._tokens = min(
            self.capacity, self._tokens + elapsed * self.max_events_per_sec
        )

    def _record_arrival(self, now: float) -> float:
        self._recent_arrivals.append(now)
        cutoff = now - self.rate_window_s
        while self._recent_arrivals and self._recent_arrivals[0] < cutoff:
            self._recent_arrivals.popleft()
        return len(self._recent_arrivals) / self.rate_window_s

    @property
    def current_rate_lps(self) -> float:
        """Estimated incoming event rate (lines per second) over the sliding window."""
        now = self._clock()
        cutoff = now - self.rate_window_s
        while self._recent_arrivals and self._recent_arrivals[0] < cutoff:
            self._recent_arrivals.popleft()
        return len(self._recent_arrivals) / self.rate_window_s

    def _apply_tempo_modulation(
        self, event: SoundEvent, rate_lps: float
    ) -> SoundEvent:
        """Subtly tighten duration and lift pitch of normal clicks during heavy bursts."""
        if not self.tempo_boost or event.priority != PRIORITY_NORMAL:
            return event
        if rate_lps <= 12.0:
            return event

        # Smoothly map 12..250+ lines/s into a [0.0, 1.0] intensity factor.
        intensity = min(1.0, (rate_lps - 12.0) / 238.0)
        # Slightly shorten normal clicks (down to 65%) and nudge pitch up up to +3 semitones.
        duration_scale = 1.0 - (0.35 * intensity)
        pitch_scale = 2.0 ** ((3.0 * intensity) / 12.0)
        gain_scale = 1.0 - (0.25 * intensity)

        return SoundEvent(
            kind=event.kind,
            pitch_hz=round(event.pitch_hz * pitch_scale, 2),
            duration_ms=max(12.0, round(event.duration_ms * duration_scale, 2)),
            gain=max(0.02, round(event.gain * gain_scale, 4)),
            waveform=event.waveform,
            priority=event.priority,
            chord_pitches_hz=event.chord_pitches_hz,
        )

    def process(self, event: SoundEvent) -> SoundEvent | None:
        """Evaluate an incoming :class:`SoundEvent` and return it if permitted, else ``None``."""
        now = self._clock()
        self._refill(now)
        rate_lps = self._record_arrival(now)

        self.stats.total_seen += 1
        is_error = event.priority >= PRIORITY_ERROR
        is_warn = event.kind == "warn"
        if is_error:
            self.stats.error_seen += 1
        elif is_warn:
            self.stats.warn_seen += 1

        # High-priority ERROR events preempt token exhaustion so they are never drowned
        # by normal log floods, while still applying a brief minimum spacing against error storms.
        if is_error:
            if (
                self._last_error_emit is not None
                and (now - self._last_error_emit) < self.error_min_interval_s
            ):
                self.stats.total_dropped += 1
                return None
            self._last_error_emit = now
            self._tokens = max(0.0, self._tokens - 1.0)
            self.stats.total_emitted += 1
            self.stats.error_emitted += 1
            return event

        # Briefly suppress normal clicks right after an error chord so the alert remains clear.
        if (
            event.priority <= PRIORITY_NORMAL
            and self._last_error_emit is not None
            and (now - self._last_error_emit) < self.error_cooldown_s
        ):
            self.stats.total_dropped += 1
            return None

        if self._tokens >= 1.0:
            self._tokens -= 1.0
            self.stats.total_emitted += 1
            if is_warn:
                self.stats.warn_emitted += 1
            return self._apply_tempo_modulation(event, rate_lps)

        self.stats.total_dropped += 1
        return None
