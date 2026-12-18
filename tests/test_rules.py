"""Unit tests for regex log matching and profile/TOML rule loading."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from log_sonifier.rules import (
    PRIORITY_ERROR,
    PRIORITY_NORMAL,
    PRIORITY_WARN,
    MetricPitchMapping,
    Rule,
    RuleMatcher,
    SoundEvent,
    default_rules,
    load_rules_from_toml,
)


class TestSoundEvent:
    def test_spec_four_arg_constructor_and_frequencies(self) -> None:
        event = SoundEvent("normal", 440.0, 40.0, 0.2)
        assert event.kind == "normal"
        assert event.pitch_hz == 440.0
        assert event.duration_ms == 40.0
        assert event.gain == 0.2
        assert event.frequencies_hz == (440.0,)

    def test_chord_frequencies_include_fundamental_first(self) -> None:
        event = SoundEvent(
            "error",
            220.0,
            250.0,
            0.4,
            waveform="triangle",
            priority=PRIORITY_ERROR,
            chord_pitches_hz=(261.63, 329.63),
        )
        assert event.frequencies_hz == (220.0, 261.63, 329.63)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"kind": "", "pitch_hz": 440.0, "duration_ms": 50.0, "gain": 0.2},
            {"kind": "normal", "pitch_hz": 0.0, "duration_ms": 50.0, "gain": 0.2},
            {"kind": "normal", "pitch_hz": 440.0, "duration_ms": -1.0, "gain": 0.2},
            {"kind": "normal", "pitch_hz": 440.0, "duration_ms": 50.0, "gain": 1.5},
            {"kind": "normal", "pitch_hz": 440.0, "duration_ms": 50.0, "gain": -0.1},
            {
                "kind": "normal",
                "pitch_hz": 440.0,
                "duration_ms": 50.0,
                "gain": 0.2,
                "waveform": "sawtooth",
            },
            {
                "kind": "error",
                "pitch_hz": 220.0,
                "duration_ms": 100.0,
                "gain": 0.3,
                "chord_pitches_hz": (-100.0,),
            },
        ],
    )
    def test_invalid_sound_event_raises(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            SoundEvent(**kwargs)  # type: ignore[arg-type]


class TestRuleMatcher:
    @pytest.mark.parametrize(
        "line",
        [
            "2026-01-01 12:00:00 ERROR database connection failed",
            "[CRITICAL] disk full on /var/lib",
            "FATAL: unable to bind port 80",
            "java.lang.NullPointerException at App.java:42",
            "Traceback (most recent call last):",
            "panic: runtime error: index out of range",
        ],
    )
    def test_matches_error_patterns_with_chord_and_highest_priority(self, line: str) -> None:
        matcher = RuleMatcher(profile="ambient")
        event = matcher.match(line)

        assert event is not None
        assert event.kind == "error"
        assert event.priority == PRIORITY_ERROR
        assert len(event.frequencies_hz) >= 3

    @pytest.mark.parametrize(
        "line",
        [
            "2026-01-01 WARN cache miss ratio elevated",
            "[WARNING] retrying request in 2s",
            "DeprecationNotice: DEPRECATED endpoint called",
        ],
    )
    def test_matches_warn_patterns(self, line: str) -> None:
        matcher = RuleMatcher(profile="ambient")
        event = matcher.match(line)

        assert event is not None
        assert event.kind == "warn"
        assert event.priority == PRIORITY_WARN
        assert PRIORITY_NORMAL < event.priority < PRIORITY_ERROR

    def test_matches_normal_line_as_soft_click(self) -> None:
        matcher = RuleMatcher(profile="ambient")
        event = matcher.match("GET /api/health 200 OK 12ms")

        assert event is not None
        assert event.kind == "normal"
        assert event.priority == PRIORITY_NORMAL
        assert event.waveform == "sine"
        assert event.gain < 0.25

    def test_error_takes_precedence_over_warn_and_normal(self) -> None:
        # Even if custom rules are provided in ascending priority order,
        # RuleMatcher orders by descending priority.
        rules = list(reversed(default_rules("ambient")))
        matcher = RuleMatcher(rules)

        event = matcher.match("WARN: retry exhausted with TimeoutException")
        assert event is not None
        assert event.kind == "error"

    def test_mute_normal_suppresses_only_normal_lines(self) -> None:
        matcher = RuleMatcher(profile="ambient", mute_normal=True)

        assert matcher.match("INFO regular heartbeat log") is None
        warn_event = matcher.match("WARN slow query detected")
        error_event = matcher.match("ERROR upstream 502")
        assert warn_event is not None and warn_event.kind == "warn"
        assert error_event is not None and error_event.kind == "error"

    @pytest.mark.parametrize("line", ["", "   ", "\t\n"])
    def test_blank_lines_return_none(self, line: str) -> None:
        matcher = RuleMatcher(profile="ambient")
        assert matcher.match(line) is None

    def test_handles_replacement_chars_and_very_long_lines(self) -> None:
        matcher = RuleMatcher(profile="ambient")
        garbled = "payload=\ufffd\ufffd\ufffd " + ("x" * 100_000) + " ERROR boom"
        event = matcher.match(garbled)
        assert event is not None
        assert event.kind == "error"

    def test_profiles_ambient_vs_minimal_and_unknown(self) -> None:
        ambient = RuleMatcher(profile="ambient").match("INFO hello")
        minimal = RuleMatcher(profile="minimal").match("INFO hello")
        assert ambient is not None and minimal is not None
        assert minimal.gain < ambient.gain
        assert minimal.duration_ms < ambient.duration_ms

        with pytest.raises(ValueError, match="Unknown profile"):
            RuleMatcher(profile="heavy-metal")


class TestTomlRules:
    def test_load_custom_rules_from_toml(self, tmp_path: Path) -> None:
        toml_file = tmp_path / "custom_rules.toml"
        toml_file.write_text(
            """
[[rules]]
name = "normal"
pattern = "\\\\S"
kind = "normal"
pitch_hz = 500.0
duration_ms = 30.0
gain = 0.1
priority = 1

[[rules]]
name = "deploy_done"
pattern = "DEPLOY_OK"
kind = "success"
pitch_hz = 523.25
chord_pitches_hz = [659.25, 783.99]
duration_ms = 200.0
gain = 0.35
waveform = "sine"
priority = 8
case_sensitive = true
""",
            encoding="utf-8",
        )

        matcher = RuleMatcher.from_toml(toml_file)

        # Case-sensitive match triggers high-priority success chord
        success = matcher.match("Pipeline finished: DEPLOY_OK")
        assert success is not None
        assert success.kind == "success"
        assert success.frequencies_hz == (523.25, 659.25, 783.99)

        # Lowercase does not match case-sensitive rule -> falls back to normal
        fallback = matcher.match("Pipeline finished: deploy_ok")
        assert fallback is not None
        assert fallback.kind == "normal"

    def test_load_rules_from_toml_rejects_missing_fields(self, tmp_path: Path) -> None:
        bad_toml = tmp_path / "bad.toml"
        bad_toml.write_text(
            """
[[rules]]
name = "incomplete"
pattern = "ERROR"
""",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="missing required fields"):
            load_rules_from_toml(bad_toml)

    def test_load_rules_from_toml_rejects_invalid_regex(self, tmp_path: Path) -> None:
        bad_regex = tmp_path / "bad_regex.toml"
        bad_regex.write_text(
            """
[[rules]]
name = "broken"
pattern = "[unclosed"
kind = "error"
pitch_hz = 220.0
duration_ms = 100.0
gain = 0.3
""",
            encoding="utf-8",
        )

        with pytest.raises(re.error):
            load_rules_from_toml(bad_regex)

    def test_rule_compile_validates_parameters(self) -> None:
        with pytest.raises(ValueError):
            Rule.compile(
                name="invalid",
                pattern="ERROR",
                kind="error",
                pitch_hz=-50.0,
                duration_ms=100.0,
                gain=0.3,
            )


class TestMetricPitchMapping:
    def test_latency_maps_higher_value_to_higher_pitch(self) -> None:
        matcher = RuleMatcher(profile="ambient")
        fast = matcher.match("INFO GET /health 200 OK latency=10ms")
        slow = matcher.match("INFO GET /reports 200 OK latency=450ms")

        assert fast is not None and slow is not None
        assert fast.metric_value == pytest.approx(10.0)
        assert slow.metric_value == pytest.approx(450.0)
        assert slow.pitch_hz > fast.pitch_hz * 1.8

    def test_warn_metric_scales_chord_interval_proportionally(self) -> None:
        matcher = RuleMatcher(profile="ambient")
        base_warn = matcher.match("WARN connection pool high")
        slow_warn = matcher.match("WARNING slow query duration=900ms")

        assert base_warn is not None and slow_warn is not None
        assert slow_warn.metric_value == pytest.approx(900.0)
        assert len(slow_warn.frequencies_hz) == len(base_warn.frequencies_hz) == 2
        base_ratio = base_warn.frequencies_hz[1] / base_warn.frequencies_hz[0]
        slow_ratio = slow_warn.frequencies_hz[1] / slow_warn.frequencies_hz[0]
        assert slow_ratio == pytest.approx(base_ratio, rel=0.01)

    def test_disable_metric_pitch_keeps_base_pitch(self) -> None:
        matcher = RuleMatcher(profile="ambient", enable_metric_pitch=False)
        fast = matcher.match("INFO GET /health latency=5ms")
        slow = matcher.match("INFO GET /heavy latency=480ms")
        assert fast is not None and slow is not None
        assert fast.pitch_hz == slow.pitch_hz
        assert fast.metric_value is None

    def test_linear_scale_and_clamping(self) -> None:
        mapping = MetricPitchMapping.compile(
            pattern=r"load=(\d+(?:\.\d+)?)",
            min_value=0.0,
            max_value=100.0,
            min_pitch_hz=200.0,
            max_pitch_hz=600.0,
            scale="linear",
        )
        assert mapping.map_value_to_pitch(-50.0) == 200.0
        assert mapping.map_value_to_pitch(50.0) == 400.0
        assert mapping.map_value_to_pitch(999.0) == 600.0

    def test_metric_mapping_validation(self) -> None:
        with pytest.raises(ValueError, match="capturing group"):
            MetricPitchMapping.compile(pattern=r"latency=\d+ms")
        with pytest.raises(ValueError, match="max_value"):
            MetricPitchMapping.compile(min_value=100.0, max_value=50.0)

    def test_toml_metric_subtable_loaded(self, tmp_path: Path) -> None:
        toml_file = tmp_path / "metric_rules.toml"
        toml_file.write_text(
            """
[[rules]]
name = "req"
pattern = "REQ"
kind = "normal"
pitch_hz = 440.0
duration_ms = 40.0
gain = 0.15
priority = 1

[rules.metric]
pattern = 'ms=(\\d+)'
min_value = 0.0
max_value = 100.0
min_pitch_hz = 300.0
max_pitch_hz = 600.0
scale = "linear"
""",
            encoding="utf-8",
        )
        matcher = RuleMatcher.from_toml(toml_file)
        ev = matcher.match("REQ path=/a ms=50")
        assert ev is not None
        assert ev.metric_value == 50.0
        assert ev.pitch_hz == pytest.approx(450.0)
