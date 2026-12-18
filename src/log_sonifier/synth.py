"""Procedural ambient audio synthesis using NumPy.

All waveforms are generated in-memory with smooth ADSR envelopes, optional musical
scale quantization, subtle ambient reverb, and equal-power stereo panning—guaranteed
to stay within ``[-1.0, 1.0]`` as ``float32`` buffers (no external audio files).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from log_sonifier.rules import SoundEvent, Waveform

DEFAULT_SAMPLE_RATE = 44100

Float32Array = NDArray[np.float32]
ScaleName = Literal["none", "chromatic", "pentatonic", "minor"]
TimbreName = Literal["synth", "marimba", "glass", "kalimba"]

# Semitone offsets within an octave (C = 0) for musical scale quantization.
SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "chromatic": tuple(range(12)),
    "pentatonic": (0, 2, 4, 7, 9),  # C major / A minor pentatonic
    "minor": (0, 2, 3, 5, 7, 8, 10),  # Natural minor (Aeolian)
}
VALID_SCALES: frozenset[str] = frozenset({"none", *SCALE_INTERVALS.keys()})
VALID_TIMBRES: tuple[TimbreName, ...] = ("synth", "marimba", "glass", "kalimba")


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
    "success": ADSR(attack_ms=6.0, decay_ms=30.0, sustain_level=0.45, release_ms=70.0),
    "warn": ADSR(attack_ms=8.0, decay_ms=30.0, sustain_level=0.45, release_ms=55.0),
    "anomaly": ADSR(attack_ms=6.0, decay_ms=25.0, sustain_level=0.45, release_ms=65.0),
    "error": ADSR(attack_ms=12.0, decay_ms=55.0, sustain_level=0.55, release_ms=120.0),
    "incident": ADSR(attack_ms=15.0, decay_ms=80.0, sustain_level=0.65, release_ms=180.0),
    "idle": ADSR(attack_ms=18.0, decay_ms=45.0, sustain_level=0.40, release_ms=110.0),
}

_FALLBACK_ENVELOPE = ADSR(attack_ms=8.0, decay_ms=25.0, sustain_level=0.45, release_ms=45.0)


def quantize_frequency(freq_hz: float, scale: ScaleName = "none") -> float:
    """Snap ``freq_hz`` to the nearest note in the requested musical scale.

    Returns ``freq_hz`` unchanged when ``scale == "none"``.
    """
    if freq_hz <= 0:
        raise ValueError(f"freq_hz must be positive, got {freq_hz}")
    if scale not in VALID_SCALES:
        raise ValueError(f"Unknown scale {scale!r}. Expected one of {sorted(VALID_SCALES)}.")
    if scale == "none":
        return float(freq_hz)

    midi = 69.0 + 12.0 * math.log2(freq_hz / 440.0)
    allowed = SCALE_INTERVALS[scale]
    base_octave = int(math.floor(midi / 12.0))

    best_midi = midi
    best_dist = float("inf")
    for octave in (base_octave - 1, base_octave, base_octave + 1):
        for degree in allowed:
            candidate = float(octave * 12 + degree)
            dist = abs(candidate - midi)
            if dist < best_dist:
                best_dist = dist
                best_midi = candidate

    snapped = 440.0 * (2.0 ** ((best_midi - 69.0) / 12.0))
    return float(round(snapped, 2))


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


def generate_square_wave(
    freq_hz: float,
    duration_ms: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    phase: float = 0.0,
) -> Float32Array:
    """Generate a soft-edged retro square wave in ``[-1.0, 1.0]``.

    Uses ``tanh(6 * sin(...))`` to keep the chiptune timbre while reducing harsh aliasing.
    """
    num_samples = _validate_signal_params(freq_hz, duration_ms, sample_rate)
    if num_samples == 0:
        return np.empty(0, dtype=np.float32)

    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    wave = np.tanh(6.0 * np.sin(2.0 * np.pi * freq_hz * t + phase))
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
        segments.append(np.linspace(0.0, 1.0, attack_n, endpoint=False, dtype=np.float64))
    if decay_n > 0:
        segments.append(
            np.linspace(1.0, env_cfg.sustain_level, decay_n, endpoint=False, dtype=np.float64)
        )
    if sustain_n > 0:
        segments.append(np.full(sustain_n, env_cfg.sustain_level, dtype=np.float64))
    if release_n > 0:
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


def apply_ambient_reverb(
    samples: Float32Array,
    *,
    amount: float = 0.25,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Float32Array:
    """Add a lightweight multi-tap ambient delay tail without external DSP dependencies.

    Args:
        samples: Mono ``float32`` waveform.
        amount: Wet reverb level in ``[0.0, 1.0]``. ``0.0`` returns ``samples`` unchanged.
        sample_rate: Audio sample rate in Hz.
    """
    if not (0.0 <= amount <= 1.0):
        raise ValueError(f"reverb amount must be in [0.0, 1.0], got {amount}")
    if amount == 0.0 or samples.size == 0:
        return samples.astype(np.float32, copy=False)

    # Prime-spaced echo taps (ms) give a smooth, non-metallic ambient shimmer.
    taps = ((29.0, 0.45), (53.0, 0.30), (89.0, 0.18), (137.0, 0.10))
    max_delay = int(round(sample_rate * (taps[-1][0] / 1000.0)))
    out = np.zeros(samples.size + max_delay, dtype=np.float64)
    src = samples.astype(np.float64)
    out[: samples.size] += src

    for delay_ms, decay in taps:
        offset = int(round(sample_rate * (delay_ms / 1000.0)))
        out[offset : offset + samples.size] += src * (decay * amount)

    # Smooth fade-out on the last 4ms of the tail so it ends at exact 0.0.
    fade_n = min(out.size, max(1, int(round(sample_rate * 0.004))))
    out[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float64)
    return soft_limit(out.astype(np.float32))


def pan_mono_to_stereo(samples: Float32Array, *, pan: float = 0.0) -> Float32Array:
    """Convert a 1D mono buffer to a 2D ``(N, 2)`` stereo buffer using equal-power panning.

    ``pan = -1.0`` is hard left, ``0.0`` is center, ``+1.0`` is hard right.
    """
    if not (-1.0 <= pan <= 1.0):
        raise ValueError(f"pan must be in [-1.0, 1.0], got {pan}")
    if samples.ndim == 2 and samples.shape[1] == 2:
        return samples.astype(np.float32, copy=False)
    if samples.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    theta = (pan + 1.0) * (math.pi / 4.0)
    left_gain = math.cos(theta)
    right_gain = math.sin(theta)
    mono = samples.astype(np.float64, copy=False)
    stereo = np.column_stack((mono * left_gain, mono * right_gain))
    return soft_limit(stereo.astype(np.float32))


def generate_fm_bell(
    freq_hz: float,
    duration_ms: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Float32Array:
    """Synthesize a glassy FM bell oscillator with decaying modulation index."""
    num_samples = _validate_signal_params(freq_hz, duration_ms, sample_rate)
    if num_samples == 0:
        return np.empty(0, dtype=np.float32)
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    tau = max(0.03, (duration_ms / 1000.0) * 0.45)
    mod_index = 2.2 * np.exp(-t / tau)
    modulator = np.sin(2.0 * np.pi * (freq_hz * 2.756) * t)
    carrier = np.sin(2.0 * np.pi * freq_hz * t + mod_index * modulator)
    shimmer = 0.22 * np.exp(-t / (tau * 0.7)) * np.sin(2.0 * np.pi * (freq_hz * 2.0) * t)
    out = (carrier + shimmer) * 0.82
    return soft_limit(out.astype(np.float32))


def generate_marimba_tone(
    freq_hz: float,
    duration_ms: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Float32Array:
    """Synthesize a warm wooden marimba bar (fundamental + rapidly decaying 4th/10th overtones)."""
    num_samples = _validate_signal_params(freq_hz, duration_ms, sample_rate)
    if num_samples == 0:
        return np.empty(0, dtype=np.float32)
    t = np.arange(num_samples, dtype=np.float64) / sample_rate
    dur_s = max(0.02, duration_ms / 1000.0)
    fundamental = np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-t / (dur_s * 0.85))
    overtone_4 = 0.28 * np.sin(2.0 * np.pi * (freq_hz * 4.0) * t) * np.exp(-t / 0.028)
    mallet_strike = 0.14 * np.sin(2.0 * np.pi * (freq_hz * 9.8) * t) * np.exp(-t / 0.006)
    out = (fundamental + overtone_4 + mallet_strike) * 0.85
    return soft_limit(out.astype(np.float32))


def generate_karplus_strong(
    freq_hz: float,
    duration_ms: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    damping: float = 0.994,
) -> Float32Array:
    """Synthesize an organic plucked kalimba/harp tone via vectorized Karplus-Strong synthesis."""
    num_samples = _validate_signal_params(freq_hz, duration_ms, sample_rate)
    if num_samples == 0:
        return np.empty(0, dtype=np.float32)

    period = max(2, int(round(sample_rate / freq_hz)))
    # Deterministic per-frequency excitation burst so LRU caching & tests remain reproducible.
    seed = int(round(freq_hz * 100.0)) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    burst = rng.uniform(-1.0, 1.0, size=period).astype(np.float64)
    # Soften initial pluck with a single-pass averaging low-pass filter for warm kalimba timbre.
    ring = 0.5 * (burst + np.roll(burst, 1))
    ring -= float(np.mean(ring))

    out = np.empty(num_samples, dtype=np.float64)
    pos = 0
    while pos < num_samples:
        chunk = min(period, num_samples - pos)
        out[pos : pos + chunk] = ring[:chunk]
        pos += chunk
        ring = damping * 0.5 * (ring + np.roll(ring, 1))

    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = (out / peak) * 0.9
    return soft_limit(out.astype(np.float32))


def _generate_waveform(
    freq_hz: float,
    duration_ms: float,
    waveform: Waveform,
    sample_rate: int,
    timbre: TimbreName = "synth",
) -> Float32Array:
    if timbre == "glass":
        return generate_fm_bell(freq_hz, duration_ms, sample_rate=sample_rate)
    if timbre == "marimba":
        return generate_marimba_tone(freq_hz, duration_ms, sample_rate=sample_rate)
    if timbre == "kalimba":
        return generate_karplus_strong(freq_hz, duration_ms, sample_rate=sample_rate)
    if timbre != "synth":
        raise ValueError(
            f"Unsupported timbre {timbre!r}. Expected one of {VALID_TIMBRES}."
        )
    if waveform == "sine":
        return generate_sine_wave(freq_hz, duration_ms, sample_rate=sample_rate)
    if waveform == "triangle":
        return generate_triangle_wave(freq_hz, duration_ms, sample_rate=sample_rate)
    if waveform == "square":
        return generate_square_wave(freq_hz, duration_ms, sample_rate=sample_rate)
    raise ValueError(
        f"Unsupported waveform {waveform!r}. Expected 'sine', 'triangle', or 'square'."
    )


def synthesize_tone(
    freq_hz: float,
    duration_ms: float,
    *,
    waveform: Waveform = "sine",
    adsr: ADSR | None = None,
    gain: float = 0.3,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timbre: TimbreName = "synth",
) -> Float32Array:
    """Synthesize a single ADSR-enveloped tone guaranteed to remain in ``[-1.0, 1.0]``."""
    if gain < 0:
        raise ValueError(f"gain must be non-negative, got {gain}")

    raw = _generate_waveform(freq_hz, duration_ms, waveform, sample_rate, timbre=timbre)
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
    timbre: TimbreName = "synth",
) -> Float32Array:
    """Synthesize a multi-voice chord normalized so voice summation never clips."""
    if not frequencies_hz:
        raise ValueError("frequencies_hz must contain at least one frequency")
    if gain < 0:
        raise ValueError(f"gain must be non-negative, got {gain}")

    num_samples = _validate_signal_params(frequencies_hz[0], duration_ms, sample_rate)
    if num_samples == 0 or gain == 0.0:
        for freq in frequencies_hz[1:]:
            if freq <= 0:
                raise ValueError(f"freq_hz must be positive, got {freq}")
        return np.zeros(num_samples, dtype=np.float32)

    acc = np.zeros(num_samples, dtype=np.float64)
    for freq in frequencies_hz:
        voice = _generate_waveform(freq, duration_ms, waveform, sample_rate, timbre=timbre)
        acc += voice.astype(np.float64)

    acc /= len(frequencies_hz)
    envelope = generate_adsr_envelope(num_samples, sample_rate=sample_rate, adsr=adsr)
    shaped = acc * envelope.astype(np.float64) * float(gain)
    return soft_limit(shaped.astype(np.float32))


def synthesize_arpeggio(
    frequencies_hz: Sequence[float],
    note_duration_ms: float,
    *,
    step_ms: float = 40.0,
    waveform: Waveform = "sine",
    adsr: ADSR | None = None,
    gain: float = 0.35,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    timbre: TimbreName = "synth",
) -> Float32Array:
    """Synthesize a staggered multi-note melodic arpeggio motif strictly in ``[-1.0, 1.0]``."""
    if not frequencies_hz:
        raise ValueError("frequencies_hz must contain at least one frequency")
    if step_ms < 0:
        raise ValueError(f"step_ms must be non-negative, got {step_ms}")
    if gain < 0:
        raise ValueError(f"gain must be non-negative, got {gain}")

    note_samples = _validate_signal_params(frequencies_hz[0], note_duration_ms, sample_rate)
    if note_samples == 0 or gain == 0.0:
        for freq in frequencies_hz[1:]:
            if freq <= 0:
                raise ValueError(f"freq_hz must be positive, got {freq}")
        return np.zeros(note_samples, dtype=np.float32)

    step_samples = int(round(sample_rate * (step_ms / 1000.0)))
    total_samples = note_samples + step_samples * (len(frequencies_hz) - 1)
    acc = np.zeros(total_samples, dtype=np.float64)
    per_note_gain = gain / math.sqrt(len(frequencies_hz))

    for idx, freq in enumerate(frequencies_hz):
        note = synthesize_tone(
            freq,
            note_duration_ms,
            waveform=waveform,
            adsr=adsr,
            gain=per_note_gain,
            sample_rate=sample_rate,
            timbre=timbre,
        )
        start = idx * step_samples
        acc[start : start + note.size] += note.astype(np.float64)

    return soft_limit(acc.astype(np.float32))


@lru_cache(maxsize=256)
def _synthesize_cached(
    kind: str,
    freqs: tuple[float, ...],
    duration_ms: float,
    waveform: Waveform,
    effective_gain: float,
    sample_rate: int,
    adsr: ADSR,
    reverb: float,
    arpeggio_step_ms: float,
    timbre: TimbreName,
) -> Float32Array:
    if len(freqs) == 1:
        mono = synthesize_tone(
            freqs[0],
            duration_ms,
            waveform=waveform,
            adsr=adsr,
            gain=effective_gain,
            sample_rate=sample_rate,
            timbre=timbre,
        )
    elif arpeggio_step_ms > 0.0:
        mono = synthesize_arpeggio(
            freqs,
            duration_ms,
            step_ms=arpeggio_step_ms,
            waveform=waveform,
            adsr=adsr,
            gain=effective_gain,
            sample_rate=sample_rate,
            timbre=timbre,
        )
    else:
        mono = synthesize_chord(
            freqs,
            duration_ms,
            waveform=waveform,
            adsr=adsr,
            gain=effective_gain,
            sample_rate=sample_rate,
            timbre=timbre,
        )

    if reverb > 0.0 and effective_gain > 0.0:
        mono = apply_ambient_reverb(mono, amount=reverb, sample_rate=sample_rate)

    # Mark cached arrays read-only so callers can never mutate shared cache entries.
    mono.setflags(write=False)
    return mono


def clear_synth_cache() -> None:
    """Clear the internal LRU synthesis cache."""
    _synthesize_cached.cache_clear()


def synth_cache_info() -> object:
    """Return ``functools.lru_cache`` hit/miss statistics for waveform synthesis."""
    return _synthesize_cached.cache_info()


def synthesize_event(
    event: SoundEvent,
    *,
    master_volume: float = 1.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    adsr: ADSR | None = None,
    scale: ScaleName = "none",
    reverb: float = 0.0,
    timbre: TimbreName = "synth",
) -> Float32Array:
    """Synthesize a :class:`~log_sonifier.rules.SoundEvent` into a mono ``float32`` buffer."""
    if master_volume < 0:
        raise ValueError(f"master_volume must be non-negative, got {master_volume}")
    if not (0.0 <= reverb <= 1.0):
        raise ValueError(f"reverb must be in [0.0, 1.0], got {reverb}")

    envelope_cfg = (
        adsr if adsr is not None else DEFAULT_ENVELOPES.get(event.kind, _FALLBACK_ENVELOPE)
    )
    effective_gain = round(event.gain * master_volume, 5)
    raw_freqs = event.frequencies_hz
    freqs = (
        tuple(quantize_frequency(f, scale) for f in raw_freqs)
        if scale != "none"
        else raw_freqs
    )

    return _synthesize_cached(
        event.kind,
        freqs,
        round(event.duration_ms, 2),
        event.waveform,
        effective_gain,
        sample_rate,
        envelope_cfg,
        round(reverb, 3),
        round(event.arpeggio_step_ms, 2),
        timbre,
    )
