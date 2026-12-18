"""Unit tests for regex log matching and profile/TOML rule loading."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from log_sonifier.rules import (
    PRIORITY_ERROR,
    PRIORITY_NORMAL,
    PRIORITY_WARN,
    VALID_PROFILES,
    MetricPitchMapping,
    Rule,
    RuleMatcher,
    SoundEvent,
    default_rules,
    discover_config_path,
    load_rules_from_toml,
    service_to_pan,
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


class TestV2RulesAndStructuredParsing:
    @pytest.mark.parametrize("profile", VALID_PROFILES)
    def test_all_builtin_profiles_match_basic_events(self, profile: str) -> None:
        matcher = RuleMatcher(profile=profile)
        err = matcher.match("ERROR failure occurred")
        warn = matcher.match("WARN retry needed")
        norm = matcher.match("INFO regular activity")
        assert err is not None and err.kind == "error"
        assert warn is not None and warn.kind == "warn"
        assert norm is not None and norm.kind == "normal"

    def test_build_and_http_and_retro_profiles(self) -> None:
        build_matcher = RuleMatcher(profile="build")
        passed = build_matcher.match("tests/test_api.py PASSED")
        failed = build_matcher.match("tests/test_api.py FAILED AssertionError")
        assert passed is not None and passed.kind == "success"
        assert failed is not None and failed.kind == "error"

        http_matcher = RuleMatcher(profile="http")
        e502 = http_matcher.match('127.0.0.1 "GET /api HTTP/1.1" 502 120')
        w404 = http_matcher.match('127.0.0.1 "GET /missing HTTP/1.1" 404 42')
        assert e502 is not None and e502.kind == "error"
        assert w404 is not None and w404.kind == "warn"

        retro_matcher = RuleMatcher(profile="retro")
        retro_err = retro_matcher.match("ERROR boss defeated you")
        assert retro_err is not None and retro_err.waveform == "square"

    def test_json_and_logfmt_structured_parsing(self) -> None:
        matcher = RuleMatcher(profile="ambient")
        json_err = matcher.match(
            '{"level":"error","service":"payments","latency_ms":420,"msg":"timeout"}'
        )
        assert json_err is not None
        assert json_err.kind == "error"
        assert json_err.pan == service_to_pan("payments")

        json_info = matcher.match(
            '{"level":"info","service":"auth","latency_ms":450,"status":200}'
        )
        assert json_info is not None
        assert json_info.kind == "normal"
        assert json_info.metric_value == pytest.approx(450.0)
        assert json_info.pan == service_to_pan("auth")

        json_503 = matcher.match('{"status":503,"path":"/checkout"}')
        assert json_503 is not None and json_503.kind == "error"

        logfmt = matcher.match('ts=123 level=warn service=billing latency=300ms msg="slow"')
        assert logfmt is not None
        assert logfmt.kind == "warn"
        assert logfmt.pan == service_to_pan("billing")

    def test_ignore_patterns_and_toml_ignore_rules(self, tmp_path: Path) -> None:
        matcher = RuleMatcher(profile="ambient", ignore_patterns=[r"/healthz", r"kube-probe"])
        assert matcher.match("INFO GET /healthz 200 OK") is None
        assert matcher.match("ERROR kube-probe failed") is None
        assert matcher.match("INFO GET /orders 200 OK") is not None

        toml_file = tmp_path / "ignore.toml"
        toml_file.write_text(
            """
[[rules]]
name = "skip_health"
pattern = "/healthz"
ignore = true

[[rules]]
name = "normal"
pattern = "\\\\S"
kind = "normal"
pitch_hz = 440.0
duration_ms = 30.0
gain = 0.1
""",
            encoding="utf-8",
        )
        toml_matcher = RuleMatcher.from_toml(toml_file)
        assert toml_matcher.match("GET /healthz 200") is None
        assert toml_matcher.match("GET /api 200") is not None

    def test_auto_discover_and_hot_reload(self, tmp_path: Path) -> None:
        cfg = tmp_path / "log-sonifier.toml"
        cfg.write_text(
            """
[[rules]]
name = "normal"
pattern = "\\\\S"
kind = "normal"
pitch_hz = 400.0
duration_ms = 30.0
gain = 0.1
""",
            encoding="utf-8",
        )
        assert discover_config_path(tmp_path) == cfg

        matcher = RuleMatcher.from_toml(cfg)
        ev1 = matcher.match("hello")
        assert ev1 is not None and ev1.pitch_hz == 400.0
        assert matcher.reload_if_changed() is False

        # Modify file with a new pitch and bump mtime so hot-reload triggers cleanly.
        cfg.write_text(
            """
[[rules]]
name = "normal"
pattern = "\\\\S"
kind = "normal"
pitch_hz = 660.0
duration_ms = 30.0
gain = 0.1
""",
            encoding="utf-8",
        )
        import os

        st = cfg.stat()
        os.utime(cfg, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        assert matcher.reload_if_changed() is True
        ev2 = matcher.match("hello")
        assert ev2 is not None and ev2.pitch_hz == 660.0
