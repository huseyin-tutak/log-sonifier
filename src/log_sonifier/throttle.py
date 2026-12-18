"""Priority-aware rate limiting, error storm escalation, and adaptive tempo control."""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from log_sonifier.rules import (
    PRIORITY_ERROR,
    PRIORITY_INCIDENT,
    PRIORITY_NORMAL,
    PRIORITY_SUCCESS,
    SoundEvent,
)

_NORM_ISO_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?"
)
_NORM_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_NORM_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE)
_NORM_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_NORM_SPACE_RE = re.compile(r"\s+")


def normalize_message_signature(line: str, *, max_len: int = 100) -> str:
    """Normalize a log line into a stable signature for deduplication and top-error grouping."""
    text = line.lstrip("\ufeff").strip()
    text = _NORM_ISO_RE.sub("", text)
    text = _NORM_UUID_RE.sub("<UUID>", text)
    text = _NORM_HEX_RE.sub("<HEX>", text)
    text = _NORM_NUM_RE.sub("<N>", text)
    text = _NORM_SPACE_RE.sub(" ", text).strip()
    return text[:max_len]


@dataclass(slots=True)
class ThrottleStats:
    """Runtime counters exposed by :class:`EventThrottler`."""

    total_seen: int = 0
    total_emitted: int = 0
    total_dropped: int = 0
    error_seen: int = 0
    error_emitted: int = 0
    incident_emitted: int = 0
    warn_seen: int = 0
    warn_emitted: int = 0
    unique_errors: int = 0
    deduped_errors: int = 0
    recovery_emitted: int = 0


class EventThrottler:
    """Token-bucket rate limiter with ERROR preemption, storm escalation, and tempo scaling.

    Under dense log bursts (e.g. 200-1000 lines/s), normal and warning events are
    rate-limited to ``max_events_per_sec`` to prevent acoustic clutter, while high-priority
    events (``priority >= PRIORITY_ERROR``) bypass normal token exhaustion so critical
    alerts are still heard immediately. Sustained error storms automatically escalate into
    a deeper ``"incident"`` alarm chord.
    """

    def __init__(
        self,
        *,
        max_events_per_sec: float = 8.0,
        burst: float | None = None,
        error_min_interval_s: float = 0.08,
        error_cooldown_s: float = 0.15,
        error_escalation_threshold: int = 5,
        error_escalation_window_s: float = 2.0,
        error_dedup_window_s: float = 1.5,
        recovery_quiet_s: float = 10.0,
        tempo_boost: bool = True,
        rate_window_s: float = 1.0,
        history_window_s: float = 16.0,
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
        if error_escalation_threshold < 2:
            raise ValueError(
                f"error_escalation_threshold must be >= 2, got {error_escalation_threshold}"
            )
        if error_escalation_window_s <= 0:
            raise ValueError(
                f"error_escalation_window_s must be positive, got {error_escalation_window_s}"
            )
        if error_dedup_window_s < 0:
            raise ValueError(
                f"error_dedup_window_s must be non-negative, got {error_dedup_window_s}"
            )
        if recovery_quiet_s < 0:
            raise ValueError(
                f"recovery_quiet_s must be non-negative, got {recovery_quiet_s}"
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
        self.error_escalation_threshold = int(error_escalation_threshold)
        self.error_escalation_window_s = float(error_escalation_window_s)
        self.error_dedup_window_s = float(error_dedup_window_s)
        self.recovery_quiet_s = float(recovery_quiet_s)
        self.tempo_boost = tempo_boost
        self.rate_window_s = float(rate_window_s)
        self.history_window_s = float(history_window_s)
        self._clock = clock

        self._tokens: float = self.capacity
        self._last_refill: float | None = None
        self._last_error_emit: float | None = None
        self._last_error_seen_at: float | None = None
        self._in_incident: bool = False
        self._recent_arrivals: deque[float] = deque()
        self._recent_errors: deque[float] = deque()
        self._seen_error_signatures: dict[str, float] = {}
        self._bucket_counts: dict[int, int] = {}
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

        sec_bucket = int(now)
        self._bucket_counts[sec_bucket] = self._bucket_counts.get(sec_bucket, 0) + 1
        min_bucket = sec_bucket - int(self.history_window_s) - 2
        if len(self._bucket_counts) > int(self.history_window_s) + 8:
            for key in [k for k in self._bucket_counts if k < min_bucket]:
                del self._bucket_counts[key]

        return len(self._recent_arrivals) / self.rate_window_s

    @property
    def current_rate_lps(self) -> float:
        """Estimated incoming event rate (lines per second) over the sliding window."""
        now = self._clock()
        cutoff = now - self.rate_window_s
        while self._recent_arrivals and self._recent_arrivals[0] < cutoff:
            self._recent_arrivals.popleft()
        return len(self._recent_arrivals) / self.rate_window_s

    def rate_history(self, buckets: int = 12) -> list[int]:
        """Return per-second event counts for the last ``buckets`` seconds (oldest first)."""
        if buckets <= 0:
            return []
        current_sec = int(self._clock())
        return [
            self._bucket_counts.get(sec, 0)
            for sec in range(current_sec - buckets + 1, current_sec + 1)
        ]

    def _apply_tempo_modulation(
        self, event: SoundEvent, rate_lps: float
    ) -> SoundEvent:
        """Subtly tighten duration and lift pitch of normal clicks during heavy bursts."""
        if not self.tempo_boost or event.priority != PRIORITY_NORMAL:
            return event
        if rate_lps <= 12.0:
            return event

        intensity = min(1.0, (rate_lps - 12.0) / 238.0)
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
            metric_value=event.metric_value,
            pan=event.pan,
            service=event.service,
        )

    def _escalate_to_incident(self, event: SoundEvent) -> SoundEvent:
        """Transform a repeated error storm event into a deeper descending incident motif."""
        root = max(82.41, round(event.pitch_hz * 0.5, 2))
        return SoundEvent(
            kind="incident",
            pitch_hz=round(root * 1.4983, 2),
            chord_pitches_hz=(
                round(root * 1.1892, 2),
                root,
            ),
            duration_ms=max(event.duration_ms, 260.0),
            gain=min(0.65, round(event.gain * 1.25, 4)),
            waveform=event.waveform,
            priority=PRIORITY_INCIDENT,
            metric_value=event.metric_value,
            pan=0.0,
            arpeggio_step_ms=48.0,
            service=event.service,
        )

    @staticmethod
    def _build_recovery_event() -> SoundEvent:
        """Peaceful ascending major-9th arpeggio announcing post-incident recovery."""
        return SoundEvent(
            kind="recovery",
            pitch_hz=261.63,  # C4 -> G4 -> B4 -> D5
            chord_pitches_hz=(392.0, 493.88, 587.33),
            duration_ms=220.0,
            gain=0.32,
            waveform="sine",
            priority=PRIORITY_SUCCESS,
            pan=0.0,
            arpeggio_step_ms=55.0,
        )

    def check_recovery(self) -> SoundEvent | None:
        """Return a recovery arpeggio if an active incident has remained error-free long enough."""
        if (
            not self._in_incident
            or self.recovery_quiet_s <= 0.0
            or self._last_error_seen_at is None
        ):
            return None
        now = self._clock()
        if (now - self._last_error_seen_at) >= self.recovery_quiet_s:
            self._in_incident = False
            self.stats.recovery_emitted += 1
            return self._build_recovery_event()
        return None

    def process(
        self,
        event: SoundEvent,
        *,
        signature: str | None = None,
    ) -> SoundEvent | None:
        """Evaluate an incoming :class:`SoundEvent` and return it if permitted, else ``None``.

        When ``signature`` is supplied for error events, repeated identical error signatures
        within ``error_dedup_window_s`` are gently attenuated and held slightly longer, while
        a brand-new error signature bypasses the repeat hold so novel failures stand out.
        """
        now = self._clock()
        self._refill(now)
        rate_lps = self._record_arrival(now)

        self.stats.total_seen += 1
        is_error = event.priority >= PRIORITY_ERROR
        is_warn = event.kind == "warn"
        if is_error:
            self.stats.error_seen += 1
            self._last_error_seen_at = now
        elif is_warn:
            self.stats.warn_seen += 1

        if is_error:
            self._recent_errors.append(now)
            err_cutoff = now - self.error_escalation_window_s
            while self._recent_errors and self._recent_errors[0] < err_cutoff:
                self._recent_errors.popleft()

            is_novel_sig = False
            is_repeat_sig = False
            if signature and self.error_dedup_window_s > 0.0:
                prev_sig_time = self._seen_error_signatures.get(signature)
                if prev_sig_time is None:
                    is_novel_sig = True
                    self.stats.unique_errors += 1
                elif (now - prev_sig_time) < self.error_dedup_window_s:
                    is_repeat_sig = True

            effective_min_interval = (
                self.error_min_interval_s * 2.5 if is_repeat_sig else self.error_min_interval_s
            )
            if (
                not is_novel_sig
                and self._last_error_emit is not None
                and (now - self._last_error_emit) < effective_min_interval
            ):
                self.stats.total_dropped += 1
                if is_repeat_sig:
                    self.stats.deduped_errors += 1
                return None

            self._last_error_emit = now
            if signature and self.error_dedup_window_s > 0.0:
                self._seen_error_signatures[signature] = now
                # Keep memory bounded across long sessions.
                if len(self._seen_error_signatures) > 512:
                    oldest_key = min(
                        self._seen_error_signatures,
                        key=self._seen_error_signatures.__getitem__,
                    )
                    del self._seen_error_signatures[oldest_key]

            self._tokens = max(0.0, self._tokens - 1.0)
            self.stats.total_emitted += 1
            self.stats.error_emitted += 1

            if len(self._recent_errors) >= self.error_escalation_threshold:
                self._in_incident = True
                self.stats.incident_emitted += 1
                return self._escalate_to_incident(event)

            if is_repeat_sig:
                self.stats.deduped_errors += 1
                return SoundEvent(
                    kind=event.kind,
                    pitch_hz=event.pitch_hz,
                    duration_ms=event.duration_ms,
                    gain=max(0.05, round(event.gain * 0.75, 4)),
                    waveform=event.waveform,
                    priority=event.priority,
                    chord_pitches_hz=event.chord_pitches_hz,
                    metric_value=event.metric_value,
                    pan=event.pan,
                    arpeggio_step_ms=event.arpeggio_step_ms,
                    service=event.service,
                )
            return event

        # If an incident storm has been error-free long enough, emit the recovery melody!
        recovery = self.check_recovery()
        if recovery is not None:
            self.stats.total_emitted += 1
            return recovery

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
