"""Regex-based log line classification, metric-to-pitch mapping, and TOML rule loading."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Waveform = Literal["sine", "triangle"]
ProfileName = Literal["ambient", "minimal"]
PitchScale = Literal["linear", "log"]

VALID_WAVEFORMS: frozenset[str] = frozenset({"sine", "triangle"})
VALID_PITCH_SCALES: frozenset[str] = frozenset({"linear", "log"})

# Event priority levels: higher priority events can preempt lower ones in throttling.
PRIORITY_NORMAL = 1
PRIORITY_WARN = 5
PRIORITY_ERROR = 10

DEFAULT_METRIC_PATTERN = r"\b(?:latency|duration|elapsed|rtt)[=:\s]+(\d+(?:\.\d+)?)\s*ms\b"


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
        waveform: Oscillator waveform (``"sine"`` or ``"triangle"``).
        priority: Scheduling priority; higher values preempt lower ones under load.
        chord_pitches_hz: Optional additional frequencies played simultaneously with ``pitch_hz``.
        metric_value: Optional numeric metric extracted from the log line (e.g. latency in ms).
    """

    kind: str
    pitch_hz: float
    duration_ms: float
    gain: float
    waveform: Waveform = "sine"
    priority: int = PRIORITY_NORMAL
    chord_pitches_hz: tuple[float, ...] = ()
    metric_value: float | None = None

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

    @classmethod
    def compile(
        cls,
        *,
        name: str,
        pattern: str,
        kind: str,
        pitch_hz: float,
        duration_ms: float,
        gain: float,
        waveform: Waveform = "sine",
        priority: int = PRIORITY_NORMAL,
        chord_pitches_hz: Sequence[float] = (),
        metric_mapping: MetricPitchMapping | None = None,
        flags: int = re.IGNORECASE,
    ) -> Rule:
        """Compile a regex pattern string into a validated :class:`Rule`."""
        compiled = re.compile(pattern, flags)
        chord_tuple = tuple(float(freq) for freq in chord_pitches_hz)
        # Validate acoustic parameters eagerly via SoundEvent.
        SoundEvent(
            kind=kind,
            pitch_hz=float(pitch_hz),
            duration_ms=float(duration_ms),
            gain=float(gain),
            waveform=waveform,
            priority=priority,
            chord_pitches_hz=chord_tuple,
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
        )

    def to_event(
        self,
        line: str | None = None,
        *,
        enable_metric_pitch: bool = True,
    ) -> SoundEvent:
        """Build the :class:`SoundEvent` associated with this rule.

        When ``enable_metric_pitch`` is ``True`` and ``metric_mapping`` matches a numeric
        value in ``line``, the fundamental frequency (and any chord pitches proportionally)
        are shifted to reflect the captured metric.
        """
        pitch_hz = self.pitch_hz
        chord_pitches = self.chord_pitches_hz
        metric_value: float | None = None

        if enable_metric_pitch and line is not None and self.metric_mapping is not None:
            extracted = self.metric_mapping.extract_value(line)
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
        )


def default_rules(profile: str = "ambient") -> list[Rule]:
    """Return the built-in rule set for the requested acoustic profile.

    Supported profiles:
        - ``"ambient"``: Soft high-register sine click for normal lines,
          short minor interval for ``WARN``, and a warm minor triad for ``ERROR`` / ``Exception``.
        - ``"minimal"``: Quieter, shorter cues suitable for long background sessions.
    """
    normalized = profile.strip().lower()
    latency_map = default_metric_mapping()

    if normalized == "ambient":
        return [
            Rule.compile(
                name="error",
                pattern=r"\b(ERROR|CRITICAL|FATAL|PANIC)\b|\b\w*Exception\b|\bTraceback\b",
                kind="error",
                # Warm A-minor triad (A3, C4, E4) — noticeable without piercing highs.
                pitch_hz=220.0,
                chord_pitches_hz=(261.63, 329.63),
                duration_ms=260.0,
                gain=0.45,
                waveform="triangle",
                priority=PRIORITY_ERROR,
            ),
            Rule.compile(
                name="warn",
                pattern=r"\b(WARN|WARNING|DEPRECATED)\b",
                kind="warn",
                # Short minor third interval (D4 + F4), pitch-responsive to latency/duration.
                pitch_hz=293.66,
                chord_pitches_hz=(349.23,),
                duration_ms=130.0,
                gain=0.28,
                waveform="triangle",
                priority=PRIORITY_WARN,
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
                # Subtle soft click (C5 sine), pitch-responsive to latency=..ms.
                pitch_hz=523.25,
                duration_ms=35.0,
                gain=0.12,
                waveform="sine",
                priority=PRIORITY_NORMAL,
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

    raise ValueError(f"Unknown profile {profile!r}. Supported profiles: 'ambient', 'minimal'.")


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


def load_rules_from_toml(path: str | Path) -> list[Rule]:
    """Load and compile sound rules from a TOML configuration file.

    Expected TOML schema::

        [[rules]]
        name = "error"
        pattern = "\\bERROR\\b"
        kind = "error"
        pitch_hz = 220.0
        chord_pitches_hz = [261.63, 329.63]
        duration_ms = 260.0
        gain = 0.45
        waveform = "triangle"
        priority = 10
        case_sensitive = false

        [rules.metric]  # optional
        pattern = '(?:latency|duration)=(\\d+(?:\\.\\d+)?)ms'
        min_value = 0.0
        max_value = 500.0
        min_pitch_hz = 330.0
        max_pitch_hz = 880.0
        scale = "log"
    """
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
        waveform: Waveform = "triangle" if waveform_raw == "triangle" else "sine"
        metric_mapping = _parse_metric_table(entry, str(entry["name"]))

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
                flags=flags,
            )
        )

    return rules


class RuleMatcher:
    """Matches incoming log lines against prioritized compiled regex rules."""

    def __init__(
        self,
        rules: Sequence[Rule] | None = None,
        *,
        profile: str = "ambient",
        mute_normal: bool = False,
        enable_metric_pitch: bool = True,
    ) -> None:
        source_rules = list(rules) if rules is not None else default_rules(profile)
        # Stable sort descending by priority so higher-priority rules (e.g. ERROR)
        # always win over lower-priority ones (e.g. WARN, normal) on the same line.
        self._rules: tuple[Rule, ...] = tuple(
            sorted(source_rules, key=lambda r: r.priority, reverse=True)
        )
        self.mute_normal = mute_normal
        self.enable_metric_pitch = enable_metric_pitch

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
    ) -> RuleMatcher:
        """Create a :class:`RuleMatcher` from a TOML rule file."""
        return cls(
            load_rules_from_toml(path),
            mute_normal=mute_normal,
            enable_metric_pitch=enable_metric_pitch,
        )

    def match(self, line: str) -> SoundEvent | None:
        """Match a single log line and return a :class:`SoundEvent` or ``None``.

        Blank or whitespace-only lines never emit a sound event.
        When ``mute_normal`` is enabled, events with ``kind == "normal"`` are suppressed.
        """
        if not line or not line.strip():
            return None

        for rule in self._rules:
            if rule.pattern.search(line):
                if self.mute_normal and rule.kind == "normal":
                    return None
                return rule.to_event(
                    line,
                    enable_metric_pitch=self.enable_metric_pitch,
                )

        return None
