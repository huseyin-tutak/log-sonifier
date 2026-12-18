"""log-sonifier: Real-time procedural ambient audio monitor for terminal log streams."""

from log_sonifier.hud import HudSnapshot, LiveHUD, build_status_text
from log_sonifier.player import AudioMixer, AudioPlayer, write_wav_timeline
from log_sonifier.rules import (
    PRIORITY_ERROR,
    PRIORITY_NORMAL,
    PRIORITY_WARN,
    MetricPitchMapping,
    Rule,
    RuleMatcher,
    SoundEvent,
    default_metric_mapping,
    default_rules,
    load_rules_from_toml,
)
from log_sonifier.synth import (
    ADSR,
    DEFAULT_SAMPLE_RATE,
    generate_adsr_envelope,
    generate_sine_wave,
    generate_triangle_wave,
    soft_limit,
    synthesize_chord,
    synthesize_event,
    synthesize_tone,
)
from log_sonifier.throttle import EventThrottler, ThrottleStats

__version__ = "0.1.0"

__all__ = [
    "ADSR",
    "AudioMixer",
    "AudioPlayer",
    "DEFAULT_SAMPLE_RATE",
    "EventThrottler",
    "HudSnapshot",
    "LiveHUD",
    "MetricPitchMapping",
    "PRIORITY_ERROR",
    "PRIORITY_NORMAL",
    "PRIORITY_WARN",
    "Rule",
    "RuleMatcher",
    "SoundEvent",
    "ThrottleStats",
    "__version__",
    "build_status_text",
    "default_metric_mapping",
    "default_rules",
    "generate_adsr_envelope",
    "generate_sine_wave",
    "generate_triangle_wave",
    "load_rules_from_toml",
    "soft_limit",
    "synthesize_chord",
    "synthesize_event",
    "synthesize_tone",
    "write_wav_timeline",
]
