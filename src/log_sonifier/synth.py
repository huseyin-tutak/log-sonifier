"""Procedural ambient audio synthesis using NumPy.

All waveforms are generated in-memory with smooth ADSR envelopes and guaranteed
to stay within ``[-1.0, 1.0]`` as ``float32`` mono buffers (no external audio files).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from log_sonifier.rules import SoundEvent, Waveform

DEFAULT_SAMPLE_RATE = 44100

Float32Array = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class ADSR:
    """Attack-Decay-Sustain-Release envelope parameters.

    Attributes:
        attack_ms: Fade-in time from 0.0 to 1.0 in milliseconds.
        decay_ms: Transition time from 1.0 to ``sustain_level`` in milliseconds.
        sustain_level: Steady amplitude level during sustain, in ``[0.0, 1.0]``.
        release_ms: Fade-out time from ``sustain_level`` to 0.0 in milliseconds.
    """

    attack_ms: float = 8.0
    decay_ms: float = 25.0
    sustain_level: float = 0.5
    release_ms: float = 45.0

    def __post_init__(self) -> None:
        if self.attack_ms < 0:
            raise ValueError(f"attack_ms must be non-negative, got {self.attack_ms}")
        if self.decay_ms < 0:
            raise ValueError(f"decay_ms must be non-negative, got {self.decay_ms}")
        if self.release_ms < 0:
            raise ValueError(f"release_ms must be non-negative, got {self.release_ms}")
        if not (0.0 <= self.sustain_level <= 1.0):
            raise ValueError(
                f"sustain_level must be in [0.0, 1.0], got {self.sustain_level}"
            )


DEFAULT_ENVELOPES: dict[str, ADSR] = {
    "normal": ADSR(attack_ms=3.0, decay_ms=10.0, sustain_level=0.15, release_ms=18.0),
    "warn": ADSR(attack_ms=8.0, decay_ms=30.0, sustain_level=0.45, release_ms=55.0),
    "error": ADSR(attack_ms=12.0, decay_ms=55.0, sustain_level=0.55, release_ms=120.0),
}

_FALLBACK_ENVELOPE = ADSR(attack_ms=8.0, decay_ms=25.0, sustain_level=0.45, release_ms=45.0)


def _validate_signal_params(
    freq_hz: float, duration_ms: float, sample_rate: int
) -> int:
    if freq_hz <= 0:
        raise ValueError(f"freq_hz must be positive, got {freq_hz}")
    if duration_ms < 0:
        raise ValueError(f"duration_ms must be non-negative, got {duration_ms}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    return int(round(sample_rate * (duration_ms / 1000.0)))


def generate_sine_wave(
    freq_hz: float,
    duration_ms: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    phase: float = 0.0,
) -> Float32Array:
    """Generate a mono sine wave in ``[-1.0, 1.0]``."""
    num_samples = _validate_signal_params(freq_hz, duration_ms, sample_rate)
    if num_samples == 0:
        return np.empty(0, dtype=np.float32)

    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    wave = np.sin(2.0 * np.pi * freq_hz * t + phase)
    return wave.astype(np.float32)


def generate_triangle_wave(
    freq_hz: float,
    duration_ms: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    phase: float = 0.0,
) -> Float32Array:
    """Generate a mono triangle wave in ``[-1.0, 1.0]``.

    Uses ``(2 / pi) * arcsin(sin(2 * pi * f * t + phase))`` which is phase-aligned
    with :func:`generate_sine_wave` and strictly bounded to ``[-1.0, 1.0]``.
    """
    num_samples = _validate_signal_params(freq_hz, duration_ms, sample_rate)
    if num_samples == 0:
        return np.empty(0, dtype=np.float32)

    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    wave = (2.0 / np.pi) * np.arcsin(np.sin(2.0 * np.pi * freq_hz * t + phase))
    return wave.astype(np.float32)


def generate_adsr_envelope(
    num_samples: int,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    adsr: ADSR | None = None,
) -> Float32Array:
    """Generate a smooth ADSR envelope of exact length ``num_samples`` in ``[0.0, 1.0]``.

    If ``attack + decay + release`` exceeds the available sample count, each stage is
    proportionally scaled down so the envelope still ramps smoothly without hard clicks.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if num_samples == 0:
        return np.empty(0, dtype=np.float32)

    env_cfg = adsr if adsr is not None else _FALLBACK_ENVELOPE

    attack_n = int(round(sample_rate * (env_cfg.attack_ms / 1000.0)))
    decay_n = int(round(sample_rate * (env_cfg.decay_ms / 1000.0)))
    release_n = int(round(sample_rate * (env_cfg.release_ms / 1000.0)))

    total_adr = attack_n + decay_n + release_n
    if total_adr > num_samples and total_adr > 0:
        scale = num_samples / total_adr
        attack_n = int(attack_n * scale)
        decay_n = int(decay_n * scale)
        release_n = int(release_n * scale)
        # Distribute any rounding remainder to release (or attack if release is 0).
        remainder = num_samples - (attack_n + decay_n + release_n)
        if remainder > 0:
            if env_cfg.release_ms > 0:
                release_n += remainder
            elif env_cfg.attack_ms > 0:
                attack_n += remainder
            else:
                decay_n += remainder

    sustain_n = max(0, num_samples - (attack_n + decay_n + release_n))

    segments: list[NDArray[np.float64]] = []
    if attack_n > 0:
        # Linear ramp from 0.0 up to 1.0.
        segments.append(np.linspace(0.0, 1.0, attack_n, endpoint=False, dtype=np.float64))
    if decay_n > 0:
        # Transition from 1.0 down to sustain_level.
        segments.append(
            np.linspace(1.0, env_cfg.sustain_level, decay_n, endpoint=False, dtype=np.float64)
        )
    if sustain_n > 0:
        segments.append(np.full(sustain_n, env_cfg.sustain_level, dtype=np.float64))
    if release_n > 0:
        # Fade smoothly down to exact 0.0 on the final sample to avoid speaker pops.
        start_level = env_cfg.sustain_level if (decay_n > 0 or sustain_n > 0) else 1.0
        segments.append(np.linspace(start_level, 0.0, release_n, endpoint=True, dtype=np.float64))

    if not segments:
        return np.full(num_samples, env_cfg.sustain_level, dtype=np.float32)

    envelope = np.concatenate(segments)
    return np.clip(envelope, 0.0, 1.0).astype(np.float32)


def soft_limit(samples: Float32Array, *, drive: float = 1.0) -> Float32Array:
    """Apply smooth saturation so mixed audio never clips outside ``[-1.0, 1.0]``.

    Quiet signals remain nearly linear while peaks approaching ±1.0 are gently rounded.
    """
    if drive <= 0:
        raise ValueError(f"drive must be positive, got {drive}")
    if samples.size == 0:
        return samples.astype(np.float32, copy=True)

    arr = samples.astype(np.float64, copy=False)
    peak = float(np.max(np.abs(arr)))
    if peak <= 1.0 and drive == 1.0:
        return arr.astype(np.float32)

    limited = np.tanh(arr * drive)
    return np.clip(limited, -1.0, 1.0).astype(np.float32)


def _generate_waveform(
    freq_hz: float,
    duration_ms: float,
    waveform: Waveform,
    sample_rate: int,
) -> Float32Array:
    if waveform == "sine":
        return generate_sine_wave(freq_hz, duration_ms, sample_rate=sample_rate)
    if waveform == "triangle":
        return generate_triangle_wave(freq_hz, duration_ms, sample_rate=sample_rate)
    raise ValueError(f"Unsupported waveform {waveform!r}. Expected 'sine' or 'triangle'.")


def synthesize_tone(
    freq_hz: float,
    duration_ms: float,
    *,
    waveform: Waveform = "sine",
    adsr: ADSR | None = None,
    gain: float = 0.3,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Float32Array:
    """Synthesize a single ADSR-enveloped tone guaranteed to remain in ``[-1.0, 1.0]``."""
    if gain < 0:
        raise ValueError(f"gain must be non-negative, got {gain}")

    raw = _generate_waveform(freq_hz, duration_ms, waveform, sample_rate)
    if raw.size == 0 or gain == 0.0:
        return np.zeros(raw.size, dtype=np.float32)

    envelope = generate_adsr_envelope(raw.size, sample_rate=sample_rate, adsr=adsr)
    shaped = raw.astype(np.float64) * envelope.astype(np.float64) * float(gain)
    return soft_limit(shaped.astype(np.float32))


def synthesize_chord(
    frequencies_hz: Sequence[float],
    duration_ms: float,
    *,
    waveform: Waveform = "triangle",
    adsr: ADSR | None = None,
    gain: float = 0.35,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Float32Array:
    """Synthesize a multi-voice chord normalized so voice summation never clips."""
    if not frequencies_hz:
        raise ValueError("frequencies_hz must contain at least one frequency")
    if gain < 0:
        raise ValueError(f"gain must be non-negative, got {gain}")

    num_samples = _validate_signal_params(frequencies_hz[0], duration_ms, sample_rate)
    if num_samples == 0 or gain == 0.0:
        # Still validate remaining frequencies.
        for freq in frequencies_hz[1:]:
            if freq <= 0:
                raise ValueError(f"freq_hz must be positive, got {freq}")
        return np.zeros(num_samples, dtype=np.float32)

    acc = np.zeros(num_samples, dtype=np.float64)
    for freq in frequencies_hz:
        voice = _generate_waveform(freq, duration_ms, waveform, sample_rate)
        acc += voice.astype(np.float64)

    # Normalize by voice count to preserve headroom before applying envelope and gain.
    acc /= len(frequencies_hz)
    envelope = generate_adsr_envelope(num_samples, sample_rate=sample_rate, adsr=adsr)
    shaped = acc * envelope.astype(np.float64) * float(gain)
    return soft_limit(shaped.astype(np.float32))


def synthesize_event(
    event: SoundEvent,
    *,
    master_volume: float = 1.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    adsr: ADSR | None = None,
) -> Float32Array:
    """Synthesize a :class:`~log_sonifier.rules.SoundEvent` into a mono ``float32`` buffer."""
    if master_volume < 0:
        raise ValueError(f"master_volume must be non-negative, got {master_volume}")

    envelope_cfg = (
        adsr if adsr is not None else DEFAULT_ENVELOPES.get(event.kind, _FALLBACK_ENVELOPE)
    )
    effective_gain = event.gain * master_volume
    freqs = event.frequencies_hz

    if len(freqs) == 1:
        return synthesize_tone(
            freqs[0],
            event.duration_ms,
            waveform=event.waveform,
            adsr=envelope_cfg,
            gain=effective_gain,
            sample_rate=sample_rate,
        )

    return synthesize_chord(
        freqs,
        event.duration_ms,
        waveform=event.waveform,
        adsr=envelope_cfg,
        gain=effective_gain,
        sample_rate=sample_rate,
    )
