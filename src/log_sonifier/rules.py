"""Regex + structured (JSON/logfmt) log classification, metric-to-pitch, and TOML rules."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Waveform = Literal["sine", "triangle", "square"]
ProfileName = Literal[
    "ambient", "minimal", "pentatonic", "build", "http", "retro", "k8s", "database"
]
PitchScale = Literal["linear", "log"]

VALID_WAVEFORMS: frozenset[str] = frozenset({"sine", "triangle", "square"})
VALID_PITCH_SCALES: frozenset[str] = frozenset({"linear", "log"})
VALID_PROFILES: tuple[str, ...] = (
    "ambient",
    "minimal",
    "pentatonic",
    "build",
    "http",
    "retro",
    "k8s",
    "database",
)

# Event priority levels: higher priority events can preempt lower ones in throttling.
PRIORITY_NORMAL = 1
PRIORITY_SUCCESS = 3
PRIORITY_WARN = 5
PRIORITY_ANOMALY = 7
PRIORITY_ERROR = 10
PRIORITY_INCIDENT = 15

DEFAULT_METRIC_PATTERN = r"\b(?:latency|duration|elapsed|rtt)[=:\s]+(\d+(?:\.\d+)?)\s*ms\b"

_LOGFMT_LEVEL_RE = re.compile(
    r"\b(?:level|lvl|severity)=['\"]?(debug|info|warn|warning|error|err|fatal|critical|panic)\b",
    re.IGNORECASE,
)
_LOGFMT_SERVICE_RE = re.compile(
    r"\b(?:service|component|app|logger)=['\"]?([a-zA-Z0-9._-]+)",
    re.IGNORECASE,
)
_JSON_ERROR_LEVELS: frozenset[str] = frozenset({"error", "err", "fatal", "critical", "panic"})
_JSON_WARN_LEVELS: frozenset[str] = frozenset({"warn", "warning", "deprecated"})
_JSON_LATENCY_KEYS: tuple[str, ...] = (
    "latency_ms",
    "duration_ms",
    "elapsed_ms",
    "rtt_ms",
    "latency",
    "duration",
)
_JSON_SERVICE_KEYS: tuple[str, ...] = ("service", "component", "app", "logger", "container")


def service_to_pan(service_name: str, *, max_spread: float = 0.55) -> float:
    """Deterministically map a service name into a stereo pan in ``[-spread, +spread]``."""
    digest = hashlib.blake2b(service_name.encode("utf-8", errors="ignore"), digest_size=2).digest()
    unit = int.from_bytes(digest, "big") / 65535.0  # [0.0, 1.0]
    return round((unit * 2.0 - 1.0) * max_spread, 3)


@dataclass(frozen=True, slots=True)
class MetricPitchMapping:
    """Maps a numeric value captured from a log line (e.g. ``latency=450ms``) to pitch in Hz."""

    pattern: re.Pattern[str]
    min_value: float = 0.0
    max_value: float = 500.0
    min_pitch_hz: float = 329.63  # E4
    max_pitch_hz: float = 880.0  # A5
    scale: PitchScale = "log"

    def __post_init__(self) -> None:
        if self.pattern.groups < 1:
            raise ValueError("metric pattern must contain at least one capturing group")
        if self.max_value <= self.min_value:
            raise ValueError(
                f"max_value ({self.max_value}) must be greater than min_value ({self.min_value})"
            )
        if self.min_pitch_hz <= 0 or self.max_pitch_hz <= 0:
            raise ValueError("min_pitch_hz and max_pitch_hz must be positive")
        if self.scale not in VALID_PITCH_SCALES:
            raise ValueError(
                f"scale must be one of {sorted(VALID_PITCH_SCALES)}, got {self.scale!r}"
            )

    @classmethod
    def compile(
        cls,
        *,
        pattern: str = DEFAULT_METRIC_PATTERN,
        min_value: float = 0.0,
        max_value: float = 500.0,
        min_pitch_hz: float = 329.63,
        max_pitch_hz: float = 880.0,
        scale: PitchScale = "log",
        flags: int = re.IGNORECASE,
    ) -> MetricPitchMapping:
        """Compile a regex pattern string into a :class:`MetricPitchMapping`."""
        return cls(
            pattern=re.compile(pattern, flags),
            min_value=float(min_value),
            max_value=float(max_value),
            min_pitch_hz=float(min_pitch_hz),
            max_pitch_hz=float(max_pitch_hz),
            scale=scale,
        )

    def extract_value(self, line: str) -> float | None:
        """Extract the numeric metric from ``line``, or return ``None`` if absent."""
        match = self.pattern.search(line)
        if match is None:
            return None
        try:
            value = float(match.group(1))
        except (IndexError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        return value

    def map_value_to_pitch(self, value: float) -> float:
        """Map a numeric measurement into ``[min_pitch_hz, max_pitch_hz]``."""
        clamped = min(max(value, self.min_value), self.max_value)
        norm = (clamped - self.min_value) / (self.max_value - self.min_value)
        if self.scale == "linear":
            pitch = self.min_pitch_hz + norm * (self.max_pitch_hz - self.min_pitch_hz)
        else:
            pitch = self.min_pitch_hz * ((self.max_pitch_hz / self.min_pitch_hz) ** norm)
        return round(pitch, 2)


def default_metric_mapping() -> MetricPitchMapping:
    """Return the built-in latency/duration (ms) to musical pitch mapping."""
    return MetricPitchMapping.compile()


@dataclass(frozen=True, slots=True)
class SoundEvent:
    """Acoustic representation of a matched log line.

    Attributes:
        kind: Semantic category of the event (e.g. ``"normal"``, ``"warn"``, ``"error"``).
        pitch_hz: Fundamental frequency in Hertz.
        duration_ms: Total tone duration in milliseconds.
        gain: Relative amplitude in ``[0.0, 1.0]``.
        waveform: Oscillator waveform (``"sine"``, ``"triangle"``, or ``"square"``).
        priority: Scheduling priority; higher values preempt lower ones under load.
        chord_pitches_hz: Optional additional frequencies played simultaneously with ``pitch_hz``.
        metric_value: Optional numeric metric extracted from the log line (e.g. latency in ms).
        pan: Stereo pan position in ``[-1.0, 1.0]`` (``-1`` left, ``0`` center, ``+1`` right).
    """

    kind: str
    pitch_hz: float
    duration_ms: float
    gain: float
    waveform: Waveform = "sine"
    priority: int = PRIORITY_NORMAL
    chord_pitches_hz: tuple[float, ...] = ()
    metric_value: float | None = None
    pan: float = 0.0
    arpeggio_step_ms: float = 0.0
    service: str | None = None

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("kind must be a non-empty string")
        if self.pitch_hz <= 0:
            raise ValueError(f"pitch_hz must be positive, got {self.pitch_hz}")
        if self.duration_ms < 0:
            raise ValueError(f"duration_ms must be non-negative, got {self.duration_ms}")
        if not (0.0 <= self.gain <= 1.0):
            raise ValueError(f"gain must be in [0.0, 1.0], got {self.gain}")
        if self.waveform not in VALID_WAVEFORMS:
            raise ValueError(
                f"waveform must be one of {sorted(VALID_WAVEFORMS)}, got {self.waveform!r}"
            )
        if not (-1.0 <= self.pan <= 1.0):
            raise ValueError(f"pan must be in [-1.0, 1.0], got {self.pan}")
        if self.arpeggio_step_ms < 0:
            raise ValueError(
                f"arpeggio_step_ms must be non-negative, got {self.arpeggio_step_ms}"
            )
        for freq in self.chord_pitches_hz:
            if freq <= 0:
                raise ValueError(f"All chord pitches must be positive, got {freq}")

    @property
    def frequencies_hz(self) -> tuple[float, ...]:
        """Return the fundamental frequency plus any accompanying chord frequencies."""
        if not self.chord_pitches_hz:
            return (self.pitch_hz,)
        return (self.pitch_hz, *self.chord_pitches_hz)


@dataclass(frozen=True, slots=True)
class Rule:
    """A compiled regex rule that maps matching log lines to a :class:`SoundEvent`."""

    name: str
    pattern: re.Pattern[str]
    kind: str
    pitch_hz: float
    duration_ms: float
    gain: float
    waveform: Waveform = "sine"
    priority: int = PRIORITY_NORMAL
    chord_pitches_hz: tuple[float, ...] = ()
    metric_mapping: MetricPitchMapping | None = None
    pan: float = 0.0
    arpeggio_step_ms: float = 0.0
    ignore: bool = False

    @classmethod
    def compile(
        cls,
        *,
        name: str,
        pattern: str,
        kind: str = "normal",
        pitch_hz: float = 440.0,
        duration_ms: float = 35.0,
        gain: float = 0.12,
        waveform: Waveform = "sine",
        priority: int = PRIORITY_NORMAL,
        chord_pitches_hz: Sequence[float] = (),
        metric_mapping: MetricPitchMapping | None = None,
        pan: float = 0.0,
        arpeggio_step_ms: float = 0.0,
        ignore: bool = False,
        flags: int = re.IGNORECASE,
    ) -> Rule:
        """Compile a regex pattern string into a validated :class:`Rule`."""
        compiled = re.compile(pattern, flags)
        chord_tuple = tuple(float(freq) for freq in chord_pitches_hz)
        if not ignore:
            SoundEvent(
                kind=kind,
                pitch_hz=float(pitch_hz),
                duration_ms=float(duration_ms),
                gain=float(gain),
                waveform=waveform,
                priority=priority,
                chord_pitches_hz=chord_tuple,
                pan=float(pan),
                arpeggio_step_ms=float(arpeggio_step_ms),
            )
        return cls(
            name=name,
            pattern=compiled,
            kind=kind,
            pitch_hz=float(pitch_hz),
            duration_ms=float(duration_ms),
            gain=float(gain),
            waveform=waveform,
            priority=priority,
            chord_pitches_hz=chord_tuple,
            metric_mapping=metric_mapping,
            pan=float(pan),
            arpeggio_step_ms=float(arpeggio_step_ms),
            ignore=ignore,
        )

    def to_event(
        self,
        line: str | None = None,
        *,
        enable_metric_pitch: bool = True,
        metric_override: float | None = None,
        pan_override: float | None = None,
        service: str | None = None,
    ) -> SoundEvent:
        """Build the :class:`SoundEvent` associated with this rule."""
        pitch_hz = self.pitch_hz
        chord_pitches = self.chord_pitches_hz
        metric_value: float | None = None

        if enable_metric_pitch and self.metric_mapping is not None:
            extracted = (
                metric_override
                if metric_override is not None
                else (self.metric_mapping.extract_value(line) if line is not None else None)
            )
            if extracted is not None:
                metric_value = extracted
                mapped_pitch = self.metric_mapping.map_value_to_pitch(extracted)
                if chord_pitches:
                    ratio = mapped_pitch / self.pitch_hz
                    chord_pitches = tuple(round(f * ratio, 2) for f in chord_pitches)
                pitch_hz = mapped_pitch

        return SoundEvent(
            kind=self.kind,
            pitch_hz=pitch_hz,
            duration_ms=self.duration_ms,
            gain=self.gain,
            waveform=self.waveform,
            priority=self.priority,
            chord_pitches_hz=chord_pitches,
            metric_value=metric_value,
            pan=self.pan if pan_override is None else pan_override,
            arpeggio_step_ms=self.arpeggio_step_ms,
            service=service,
        )


def default_rules(profile: str = "ambient") -> list[Rule]:
    """Return the built-in rule set for the requested acoustic profile.

    Supported profiles:
        - ``"ambient"``: Soft high-register sine click, minor interval for ``WARN``,
          warm A-minor triad for ``ERROR`` / ``Exception``.
        - ``"minimal"``: Quieter, shorter cues suitable for long background sessions.
        - ``"pentatonic"``: Warm C-pentatonic tones designed for zero ear fatigue.
        - ``"build"``: Tailored for compiler/test runners (``PASSED``/``OK`` vs ``FAILED``).
        - ``"http"``: HTTP status-code aware (``5xx`` error, ``4xx`` warn, ``2xx`` normal).
        - ``"retro"``: 8-bit chiptune square/triangle waves.
    """
    normalized = profile.strip().lower()
    latency_map = default_metric_mapping()

    if normalized == "ambient":
        return [
            Rule.compile(
                name="error",
                pattern=r"\b(ERROR|CRITICAL|FATAL|PANIC)\b|\b\w*Exception\b|\bTraceback\b",
                kind="error",
                pitch_hz=220.0,
                chord_pitches_hz=(261.63, 329.63),
                duration_ms=260.0,
                gain=0.45,
                waveform="triangle",
                priority=PRIORITY_ERROR,
                pan=0.0,
            ),
            Rule.compile(
                name="warn",
                pattern=r"\b(WARN|WARNING|DEPRECATED)\b",
                kind="warn",
                pitch_hz=293.66,
                chord_pitches_hz=(349.23,),
                duration_ms=130.0,
                gain=0.28,
                waveform="triangle",
                priority=PRIORITY_WARN,
                pan=0.25,
                metric_mapping=MetricPitchMapping.compile(
                    min_value=50.0,
                    max_value=1000.0,
                    min_pitch_hz=261.63,
                    max_pitch_hz=523.25,
                ),
            ),
            Rule.compile(
                name="normal",
                pattern=r"\S",
                kind="normal",
                pitch_hz=523.25,
                duration_ms=35.0,
                gain=0.12,
                waveform="sine",
                priority=PRIORITY_NORMAL,
                pan=0.0,
                metric_mapping=latency_map,
            ),
        ]

    if normalized == "minimal":
        return [
            Rule.compile(
                name="error",
                pattern=r"\b(ERROR|CRITICAL|FATAL|PANIC)\b|\b\w*Exception\b|\bTraceback\b",
                kind="error",
                pitch_hz=196.0,
                chord_pitches_hz=(233.08, 293.66),
                duration_ms=180.0,
                gain=0.32,
                waveform="sine",
                priority=PRIORITY_ERROR,
            ),
            Rule.compile(
                name="warn",
                pattern=r"\b(WARN|WARNING|DEPRECATED)\b",
                kind="warn",
                pitch_hz=261.63,
                chord_pitches_hz=(311.13,),
                duration_ms=90.0,
                gain=0.20,
                waveform="sine",
                priority=PRIORITY_WARN,
                pan=0.2,
            ),
            Rule.compile(
                name="normal",
                pattern=r"\S",
                kind="normal",
                pitch_hz=440.0,
                duration_ms=22.0,
                gain=0.06,
                waveform="sine",
                priority=PRIORITY_NORMAL,
                metric_mapping=latency_map,
            ),
        ]

    if normalized == "pentatonic":
        return [
            Rule.compile(
                name="error",
                pattern=r"\b(ERROR|CRITICAL|FATAL|PANIC)\b|\b\w*Exception\b|\bTraceback\b",
                kind="error",
                # Low A-minor9 ambient chord (A2, E3, C4)
                pitch_hz=146.83,
                chord_pitches_hz=(220.0, 261.63),
                duration_ms=300.0,
                gain=0.40,
                waveform="triangle",
                priority=PRIORITY_ERROR,
            ),
            Rule.compile(
                name="warn",
                pattern=r"\b(WARN|WARNING|DEPRECATED)\b",
                kind="warn",
                # Soft pentatonic fourth (D4 + G4)
                pitch_hz=293.66,
                chord_pitches_hz=(392.0,),
                duration_ms=150.0,
                gain=0.24,
                waveform="sine",
                priority=PRIORITY_WARN,
                pan=0.25,
                metric_mapping=MetricPitchMapping.compile(
                    min_value=50.0,
                    max_value=1000.0,
                    min_pitch_hz=261.63,
                    max_pitch_hz=587.33,
                ),
            ),
            Rule.compile(
                name="normal",
                pattern=r"\S",
                kind="normal",
                # Gentle C5 sine droplet
                pitch_hz=523.25,
                duration_ms=42.0,
                gain=0.10,
                waveform="sine",
                priority=PRIORITY_NORMAL,
                metric_mapping=MetricPitchMapping.compile(
                    min_value=0.0,
                    max_value=500.0,
                    min_pitch_hz=261.63,
                    max_pitch_hz=783.99,
                ),
            ),
        ]

    if normalized == "build":
        return [
            Rule.compile(
                name="error",
                pattern=(
                    r"\b(FAILED|ERROR|CRITICAL|FATAL|AssertionError)\b"
                    r"|\b\w*Exception\b|\bTraceback\b"
                ),
                kind="error",
                pitch_hz=196.0,
                chord_pitches_hz=(233.08, 293.66),
                duration_ms=280.0,
                gain=0.45,
                waveform="triangle",
                priority=PRIORITY_ERROR,
            ),
            Rule.compile(
                name="warn",
                pattern=r"\b(WARN|WARNING|SKIPPED|XFAIL|DEPRECATED)\b",
                kind="warn",
                pitch_hz=311.13,
                chord_pitches_hz=(369.99,),
                duration_ms=120.0,
                gain=0.25,
                waveform="triangle",
                priority=PRIORITY_WARN,
                pan=0.25,
            ),
            Rule.compile(
                name="success",
                pattern=r"\b(PASSED|SUCCESS|SUCCEEDED|COMPILED|BUILT|DONE|ALL CHECKS PASSED)\b",
                kind="success",
                # Bright ascending C-major arpeggio motif (C5 -> E5 -> G5)
                pitch_hz=523.25,
                chord_pitches_hz=(659.25, 783.99),
                duration_ms=130.0,
                gain=0.28,
                waveform="sine",
                priority=PRIORITY_SUCCESS,
                pan=-0.2,
                arpeggio_step_ms=42.0,
            ),
            Rule.compile(
                name="normal",
                pattern=r"\S",
                kind="normal",
                pitch_hz=440.0,
                duration_ms=28.0,
                gain=0.10,
                waveform="sine",
                priority=PRIORITY_NORMAL,
                metric_mapping=latency_map,
            ),
        ]

    if normalized == "http":
        return [
            Rule.compile(
                name="http_5xx",
                pattern=(
                    r"\b(50[0-9]|51[01])\b|\b(ERROR|CRITICAL|FATAL|PANIC)\b"
                    r"|\b\w*Exception\b"
                ),
                kind="error",
                pitch_hz=207.65,
                chord_pitches_hz=(246.94, 311.13),
                duration_ms=260.0,
                gain=0.45,
                waveform="triangle",
                priority=PRIORITY_ERROR,
            ),
            Rule.compile(
                name="http_4xx",
                pattern=r"\b(40[0-9]|41[0-9]|42[0-9])\b|\b(WARN|WARNING)\b",
                kind="warn",
                pitch_hz=293.66,
                chord_pitches_hz=(349.23,),
                duration_ms=130.0,
                gain=0.28,
                waveform="triangle",
                priority=PRIORITY_WARN,
                pan=0.3,
                metric_mapping=latency_map,
            ),
            Rule.compile(
                name="http_ok",
                pattern=r"\S",
                kind="normal",
                pitch_hz=523.25,
                duration_ms=32.0,
                gain=0.11,
                waveform="sine",
                priority=PRIORITY_NORMAL,
                metric_mapping=latency_map,
            ),
        ]

    if normalized == "retro":
        return [
            Rule.compile(
                name="error",
                pattern=r"\b(ERROR|CRITICAL|FATAL|PANIC)\b|\b\w*Exception\b|\bTraceback\b",
                kind="error",
                pitch_hz=185.0,
                chord_pitches_hz=(220.0, 277.18),
                duration_ms=220.0,
                gain=0.34,
                waveform="square",
                priority=PRIORITY_ERROR,
            ),
            Rule.compile(
                name="warn",
                pattern=r"\b(WARN|WARNING|DEPRECATED)\b",
                kind="warn",
                pitch_hz=349.23,
                chord_pitches_hz=(415.30,),
                duration_ms=105.0,
                gain=0.22,
                waveform="square",
                priority=PRIORITY_WARN,
                pan=0.3,
            ),
            Rule.compile(
                name="normal",
                pattern=r"\S",
                kind="normal",
                pitch_hz=587.33,
                duration_ms=26.0,
                gain=0.10,
                waveform="triangle",
                priority=PRIORITY_NORMAL,
                metric_mapping=latency_map,
            ),
        ]

    if normalized == "k8s":
        return [
            Rule.compile(
                name="k8s_error",
                pattern=(
                    r"\b(OOMKilled|CrashLoopBackOff|ImagePullBackOff|ErrImagePull|"
                    r"CreateContainerConfigError|Evicted|FailedScheduling|"
                    r"ERROR|CRITICAL|FATAL|PANIC)\b|\b\w*Exception\b"
                ),
                kind="error",
                pitch_hz=174.61,  # F3 dark minor triad
                chord_pitches_hz=(207.65, 261.63),
                duration_ms=280.0,
                gain=0.46,
                waveform="triangle",
                priority=PRIORITY_ERROR,
            ),
            Rule.compile(
                name="k8s_warn",
                pattern=(
                    r"\b(Unhealthy|BackOff|Probe failed|Terminating|NodeNotReady|"
                    r"FailedMount|WARN|WARNING)\b"
                ),
                kind="warn",
                pitch_hz=293.66,
                chord_pitches_hz=(349.23,),
                duration_ms=140.0,
                gain=0.28,
                waveform="triangle",
                priority=PRIORITY_WARN,
                pan=0.25,
                metric_mapping=latency_map,
            ),
            Rule.compile(
                name="k8s_ready",
                pattern=(
                    r"\b(Started container|Pod Ready|Successfully assigned|"
                    r"Successfully pulled|Rollout complete|Scaled up)\b"
                ),
                kind="success",
                pitch_hz=523.25,
                chord_pitches_hz=(659.25, 783.99),
                duration_ms=120.0,
                gain=0.25,
                waveform="sine",
                priority=PRIORITY_SUCCESS,
                pan=-0.2,
                arpeggio_step_ms=40.0,
            ),
            Rule.compile(
                name="k8s_normal",
                pattern=r"\S",
                kind="normal",
                pitch_hz=493.88,
                duration_ms=30.0,
                gain=0.10,
                waveform="sine",
                priority=PRIORITY_NORMAL,
                metric_mapping=latency_map,
            ),
        ]

    if normalized == "database":
        return [
            Rule.compile(
                name="db_error",
                pattern=(
                    r"\b(DEADLOCK|lock timeout|connection refused|too many connections|"
                    r"out of shared memory|corrupt|ERROR|FATAL|PANIC)\b|\b\w*Exception\b"
                ),
                kind="error",
                pitch_hz=164.81,  # E3 deep low rumble triad
                chord_pitches_hz=(196.0, 246.94),
                duration_ms=290.0,
                gain=0.46,
                waveform="triangle",
                priority=PRIORITY_ERROR,
            ),
            Rule.compile(
                name="db_warn",
                pattern=(
                    r"\b(slow query|replication lag|temporary file|seq scan|"
                    r"autovacuum|WARN|WARNING)\b"
                ),
                kind="warn",
                pitch_hz=277.18,
                chord_pitches_hz=(329.63,),
                duration_ms=140.0,
                gain=0.28,
                waveform="triangle",
                priority=PRIORITY_WARN,
                pan=0.25,
                metric_mapping=MetricPitchMapping.compile(
                    min_value=50.0,
                    max_value=2000.0,
                    min_pitch_hz=246.94,
                    max_pitch_hz=554.37,
                ),
            ),
            Rule.compile(
                name="db_ready",
                pattern=(
                    r"\b(checkpoint complete|recovery complete|"
                    r"ready to accept connections|vacuum complete)\b"
                ),
                kind="success",
                pitch_hz=440.0,
                chord_pitches_hz=(554.37, 659.25),
                duration_ms=125.0,
                gain=0.24,
                waveform="sine",
                priority=PRIORITY_SUCCESS,
                pan=-0.2,
                arpeggio_step_ms=42.0,
            ),
            Rule.compile(
                name="db_normal",
                pattern=r"\S",
                kind="normal",
                pitch_hz=523.25,
                duration_ms=30.0,
                gain=0.10,
                waveform="sine",
                priority=PRIORITY_NORMAL,
                metric_mapping=latency_map,
            ),
        ]

    supported = ", ".join(repr(p) for p in VALID_PROFILES)
    raise ValueError(f"Unknown profile {profile!r}. Supported profiles: {supported}.")


def _as_float(value: object, field_name: str, rule_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Rule {rule_name!r}: {field_name} must be a number, got {value!r}")
    return float(value)


def _parse_metric_table(entry: dict[str, object], rule_name: str) -> MetricPitchMapping | None:
    raw_metric = entry.get("metric")
    if raw_metric is None:
        return None
    if not isinstance(raw_metric, dict):
        raise ValueError(f"Rule {rule_name!r}: 'metric' must be a TOML table")

    pattern = str(raw_metric.get("pattern", DEFAULT_METRIC_PATTERN))
    scale_raw = str(raw_metric.get("scale", "log"))
    if scale_raw not in VALID_PITCH_SCALES:
        raise ValueError(
            f"Rule {rule_name!r}: metric.scale must be one of {sorted(VALID_PITCH_SCALES)}, "
            f"got {scale_raw!r}"
        )
    scale: PitchScale = "linear" if scale_raw == "linear" else "log"
    return MetricPitchMapping.compile(
        pattern=pattern,
        min_value=_as_float(raw_metric.get("min_value", 0.0), "metric.min_value", rule_name),
        max_value=_as_float(raw_metric.get("max_value", 500.0), "metric.max_value", rule_name),
        min_pitch_hz=_as_float(
            raw_metric.get("min_pitch_hz", 329.63), "metric.min_pitch_hz", rule_name
        ),
        max_pitch_hz=_as_float(
            raw_metric.get("max_pitch_hz", 880.0), "metric.max_pitch_hz", rule_name
        ),
        scale=scale,
    )


def discover_config_path(cwd: Path | None = None) -> Path | None:
    """Locate an auto-discovered ``log-sonifier.toml`` file if present."""
    base = cwd if cwd is not None else Path.cwd()
    candidates = (
        base / "log-sonifier.toml",
        base / ".log-sonifier.toml",
        Path.home() / ".config" / "log-sonifier" / "config.toml",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_rules_from_toml(path: str | Path) -> list[Rule]:
    """Load and compile sound rules from a TOML configuration file."""
    config_path = Path(path)
    with config_path.open("rb") as fh:
        data = tomllib.load(fh)

    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ValueError(f"TOML config {config_path} must define a non-empty [[rules]] list")

    rules: list[Rule] = []
    required_keys = ("name", "pattern", "kind", "pitch_hz", "duration_ms", "gain")
    for idx, entry in enumerate(raw_rules):
        if not isinstance(entry, dict):
            raise ValueError(f"Rule at index {idx} must be a TOML table")

        is_ignore = bool(entry.get("ignore", False))
        if is_ignore:
            if "name" not in entry or "pattern" not in entry:
                raise ValueError(f"Ignore rule at index {idx} must define 'name' and 'pattern'")
            flags = 0 if entry.get("case_sensitive", False) else re.IGNORECASE
            rules.append(
                Rule.compile(
                    name=str(entry["name"]),
                    pattern=str(entry["pattern"]),
                    priority=int(entry.get("priority", PRIORITY_INCIDENT + 10)),
                    ignore=True,
                    flags=flags,
                )
            )
            continue

        missing = [key for key in required_keys if key not in entry]
        if missing:
            raise ValueError(f"Rule at index {idx} is missing required fields: {missing}")

        flags = 0 if entry.get("case_sensitive", False) else re.IGNORECASE
        chord_pitches = entry.get("chord_pitches_hz", ())
        if not isinstance(chord_pitches, (list, tuple)):
            raise ValueError(f"Rule {entry['name']!r}: chord_pitches_hz must be a list of numbers")

        waveform_raw = entry.get("waveform", "sine")
        if waveform_raw not in VALID_WAVEFORMS:
            raise ValueError(
                f"Rule {entry['name']!r}: waveform must be one of {sorted(VALID_WAVEFORMS)}, "
                f"got {waveform_raw!r}"
            )
        waveform: Waveform
        if waveform_raw == "triangle":
            waveform = "triangle"
        elif waveform_raw == "square":
            waveform = "square"
        else:
            waveform = "sine"

        metric_mapping = _parse_metric_table(entry, str(entry["name"]))
        pan_val = _as_float(entry.get("pan", 0.0), "pan", str(entry["name"]))
        arp_val = _as_float(
            entry.get("arpeggio_step_ms", 0.0), "arpeggio_step_ms", str(entry["name"])
        )

        rules.append(
            Rule.compile(
                name=str(entry["name"]),
                pattern=str(entry["pattern"]),
                kind=str(entry["kind"]),
                pitch_hz=float(entry["pitch_hz"]),
                duration_ms=float(entry["duration_ms"]),
                gain=float(entry["gain"]),
                waveform=waveform,
                priority=int(entry.get("priority", PRIORITY_NORMAL)),
                chord_pitches_hz=[float(freq) for freq in chord_pitches],
                metric_mapping=metric_mapping,
                pan=pan_val,
                arpeggio_step_ms=arp_val,
                flags=flags,
            )
        )

    return rules


def _parse_structured_fields(
    line: str,
) -> tuple[str | None, float | None, float | None, str | None]:
    """Extract ``(kind, metric_ms, pan, service)`` from JSON or logfmt lines when present."""
    stripped = line.strip()

    # Fast-path JSON log lines (Docker / Kubernetes / structured JSON loggers).
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            kind: str | None = None
            level_raw = obj.get("level") or obj.get("severity") or obj.get("lvl")
            if isinstance(level_raw, str):
                lvl = level_raw.strip().lower()
                if lvl in _JSON_ERROR_LEVELS:
                    kind = "error"
                elif lvl in _JSON_WARN_LEVELS:
                    kind = "warn"
                else:
                    kind = "normal"

            # Check numeric HTTP status codes if level didn't already escalate to error.
            status_raw = obj.get("status") or obj.get("status_code") or obj.get("http_status")
            if isinstance(status_raw, int) and not isinstance(status_raw, bool):
                if status_raw >= 500:
                    kind = "error"
                elif status_raw >= 400 and kind != "error":
                    kind = "warn"

            metric_ms: float | None = None
            for key in _JSON_LATENCY_KEYS:
                val = obj.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    if math.isfinite(float(val)):
                        metric_ms = float(val)
                        break

            pan: float | None = None
            service_name: str | None = None
            for key in _JSON_SERVICE_KEYS:
                svc = obj.get(key)
                if isinstance(svc, str) and svc.strip():
                    service_name = svc.strip()
                    pan = service_to_pan(service_name)
                    break

            return (kind, metric_ms, pan, service_name)

    # Lightweight logfmt extraction (e.g. level=warn service=billing latency=420ms).
    kind_lf: str | None = None
    lvl_match = _LOGFMT_LEVEL_RE.search(line)
    if lvl_match is not None:
        lvl = lvl_match.group(1).lower()
        if lvl in _JSON_ERROR_LEVELS:
            kind_lf = "error"
        elif lvl in _JSON_WARN_LEVELS:
            kind_lf = "warn"

    pan_lf: float | None = None
    svc_lf: str | None = None
    svc_match = _LOGFMT_SERVICE_RE.search(line)
    if svc_match is not None:
        svc_lf = svc_match.group(1)
        pan_lf = service_to_pan(svc_lf)

    return (kind_lf, None, pan_lf, svc_lf)


class RuleMatcher:
    """Matches incoming log lines against prioritized compiled regex + structured rules."""

    def __init__(
        self,
        rules: Sequence[Rule] | None = None,
        *,
        profile: str = "ambient",
        mute_normal: bool = False,
        enable_metric_pitch: bool = True,
        parse_structured: bool = True,
        ignore_patterns: Sequence[str] = (),
        source_path: Path | None = None,
    ) -> None:
        self.mute_normal = mute_normal
        self.enable_metric_pitch = enable_metric_pitch
        self.parse_structured = parse_structured
        self._ignore_regexes: tuple[re.Pattern[str], ...] = tuple(
            re.compile(pat, re.IGNORECASE) for pat in ignore_patterns
        )
        self._source_path = source_path
        self._profile_name: str = (
            source_path.stem if source_path is not None else profile.strip().lower()
        )
        self._source_mtime_ns: int | None = (
            source_path.stat().st_mtime_ns
            if source_path is not None and source_path.exists()
            else None
        )
        source_rules = list(rules) if rules is not None else default_rules(profile)
        self._set_rules(source_rules)

    @property
    def profile_name(self) -> str:
        """Return the active profile or TOML stem name."""
        return self._profile_name

    def cycle_profile(self) -> str:
        """Switch to the next built-in acoustic profile at runtime and return its name."""
        try:
            idx = VALID_PROFILES.index(self._profile_name)
            next_profile = VALID_PROFILES[(idx + 1) % len(VALID_PROFILES)]
        except ValueError:
            next_profile = VALID_PROFILES[0]
        self._profile_name = next_profile
        self._set_rules(default_rules(next_profile))
        return next_profile

    def _set_rules(self, source_rules: Sequence[Rule]) -> None:
        # Ignore rules run first; then descending priority so ERROR beats WARN beats normal.
        self._rules: tuple[Rule, ...] = tuple(
            sorted(source_rules, key=lambda r: (r.ignore, r.priority), reverse=True)
        )
        self._by_kind: dict[str, Rule] = {}
        for rule in self._rules:
            if not rule.ignore and rule.kind not in self._by_kind:
                self._by_kind[rule.kind] = rule

    @property
    def rules(self) -> tuple[Rule, ...]:
        """Return the active rules ordered by descending priority."""
        return self._rules

    @classmethod
    def from_toml(
        cls,
        path: str | Path,
        *,
        mute_normal: bool = False,
        enable_metric_pitch: bool = True,
        parse_structured: bool = True,
        ignore_patterns: Sequence[str] = (),
    ) -> RuleMatcher:
        """Create a :class:`RuleMatcher` from a TOML rule file."""
        toml_path = Path(path)
        return cls(
            load_rules_from_toml(toml_path),
            mute_normal=mute_normal,
            enable_metric_pitch=enable_metric_pitch,
            parse_structured=parse_structured,
            ignore_patterns=ignore_patterns,
            source_path=toml_path,
        )

    def reload_if_changed(self) -> bool:
        """Reload rules from ``source_path`` if the TOML file's mtime changed.

        Returns ``True`` if rules were reloaded, ``False`` if unchanged or reload failed.
        """
        if self._source_path is None:
            return False
        try:
            mtime_ns = self._source_path.stat().st_mtime_ns
        except OSError:
            return False
        if self._source_mtime_ns is not None and mtime_ns == self._source_mtime_ns:
            return False
        try:
            new_rules = load_rules_from_toml(self._source_path)
        except (OSError, ValueError, tomllib.TOMLDecodeError, re.error):
            return False
        self._set_rules(new_rules)
        self._source_mtime_ns = mtime_ns
        return True

    def match_with_reason(self, line: str) -> tuple[SoundEvent | None, str]:
        """Match a log line and return ``(SoundEvent | None, reason_label)`` for ``--explain``."""
        if not line:
            return None, "empty"
        clean = line.lstrip("\ufeff")
        if not clean.strip():
            return None, "empty"

        # Explicit CLI --ignore patterns always silence the line immediately.
        for pattern in self._ignore_regexes:
            if pattern.search(clean):
                return None, f"ignored(cli:{pattern.pattern})"

        # Check TOML ignore rules before structured/regex matching.
        for rule in self._rules:
            if rule.ignore and rule.pattern.search(clean):
                return None, f"ignored(rule:{rule.name})"

        structured_kind: str | None = None
        structured_metric: float | None = None
        structured_pan: float | None = None
        structured_service: str | None = None
        if self.parse_structured:
            (
                structured_kind,
                structured_metric,
                structured_pan,
                structured_service,
            ) = _parse_structured_fields(clean)

        # If structured JSON/logfmt explicitly classified a known kind, prefer its rule
        # unless a higher-priority regex rule also matches the line.
        matched_rule: Rule | None = None
        for rule in self._rules:
            if rule.ignore:
                continue
            if rule.pattern.search(clean):
                matched_rule = rule
                break

        source_tag = "regex"
        if structured_kind is not None and structured_kind in self._by_kind:
            structured_rule = self._by_kind[structured_kind]
            if matched_rule is None or structured_rule.priority >= matched_rule.priority:
                matched_rule = structured_rule
                source_tag = "structured"

        if matched_rule is None:
            return None, "no-match"
        if self.mute_normal and matched_rule.kind == "normal":
            return None, "muted(normal)"

        event = matched_rule.to_event(
            clean,
            enable_metric_pitch=self.enable_metric_pitch,
            metric_override=structured_metric,
            pan_override=structured_pan,
            service=structured_service,
        )
        return event, f"rule:{matched_rule.name}({source_tag})"

    def match(self, line: str) -> SoundEvent | None:
        """Match a single log line and return a :class:`SoundEvent` or ``None``."""
        event, _reason = self.match_with_reason(line)
        return event
