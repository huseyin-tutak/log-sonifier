"""Statistical Z-score anomaly detection for latency and line-rate spikes."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from log_sonifier.rules import PRIORITY_ANOMALY, SoundEvent


@dataclass(frozen=True, slots=True)
class AnomalyHit:
    """Details of a detected statistical spike."""

    kind: str  # "latency" or "rate"
    value: float
    mean: float
    std: float
    z_score: float


class AnomalyDetector:
    """Zero-ML sliding-window Z-score detector for unexpected latency or traffic spikes.

    Maintains rolling statistics over the last ``window_size`` observations and emits
    a distinct shimmering ``"anomaly"`` :class:`SoundEvent` when a measurement exceeds
    ``mean + z_threshold * std`` (with cooldown to prevent repeated alert spam).
    """

    def __init__(
        self,
        *,
        window_size: int = 60,
        min_samples: int = 15,
        z_threshold: float = 3.0,
        min_delta_ms: float = 50.0,
        cooldown_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if window_size < 5:
            raise ValueError(f"window_size must be >= 5, got {window_size}")
        if min_samples < 3 or min_samples > window_size:
            raise ValueError(f"min_samples must be in [3, {window_size}], got {min_samples}")
        if z_threshold <= 0:
            raise ValueError(f"z_threshold must be positive, got {z_threshold}")
        if cooldown_s < 0:
            raise ValueError(f"cooldown_s must be non-negative, got {cooldown_s}")

        self.window_size = window_size
        self.min_samples = min_samples
        self.z_threshold = float(z_threshold)
        self.min_delta_ms = float(min_delta_ms)
        self.cooldown_s = float(cooldown_s)
        self._clock = clock

        self._metrics: deque[float] = deque(maxlen=window_size)
        self._last_anomaly_at: float | None = None
        self.anomalies_detected: int = 0
        self.last_hit: AnomalyHit | None = None

    def observe_metric(self, value_ms: float) -> AnomalyHit | None:
        """Record a latency/duration measurement and return an anomaly hit if spiked."""
        if not math.isfinite(value_ms) or value_ms < 0:
            return None

        hit: AnomalyHit | None = None
        if len(self._metrics) >= self.min_samples:
            n = len(self._metrics)
            mean = sum(self._metrics) / n
            variance = sum((x - mean) ** 2 for x in self._metrics) / n
            std = math.sqrt(variance)
            # Use a small std floor so flat baselines (e.g. steady 10ms) still catch huge jumps.
            effective_std = max(std, 5.0)
            z = (value_ms - mean) / effective_std

            if z >= self.z_threshold and (value_ms - mean) >= self.min_delta_ms:
                now = self._clock()
                if (
                    self._last_anomaly_at is None
                    or (now - self._last_anomaly_at) >= self.cooldown_s
                ):
                    self._last_anomaly_at = now
                    self.anomalies_detected += 1
                    hit = AnomalyHit(
                        kind="latency",
                        value=value_ms,
                        mean=round(mean, 2),
                        std=round(std, 2),
                        z_score=round(z, 2),
                    )
                    self.last_hit = hit

        # Append after evaluation so the spike itself doesn't dilute its own Z-score.
        self._metrics.append(value_ms)
        return hit

    @staticmethod
    def build_event(hit: AnomalyHit, *, pan: float = 0.0) -> SoundEvent:
        """Build a shimmering ascending arpeggio cue for a statistical anomaly."""
        return SoundEvent(
            kind="anomaly",
            pitch_hz=587.33,  # D5
            chord_pitches_hz=(880.0, 1174.66),  # A5 -> D6 shimmering fifth + octave
            duration_ms=140.0,
            gain=0.34,
            waveform="sine",
            priority=PRIORITY_ANOMALY,
            metric_value=hit.value,
            pan=pan,
            arpeggio_step_ms=32.0,
        )
