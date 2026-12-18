"""Unit tests for procedural audio synthesis in log_sonifier.synth."""

from __future__ import annotations

import numpy as np
import pytest

from log_sonifier.rules import RuleMatcher, SoundEvent
from log_sonifier.synth import (
    ADSR,
    DEFAULT_SAMPLE_RATE,
    apply_ambient_reverb,
    clear_synth_cache,
    generate_adsr_envelope,
    generate_sine_wave,
    generate_square_wave,
    generate_triangle_wave,
    pan_mono_to_stereo,
    quantize_frequency,
    soft_limit,
    synth_cache_info,
    synthesize_chord,
    synthesize_event,
    synthesize_tone,
)


def _dominant_frequency_hz(signal: np.ndarray, sample_rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(signal.astype(np.float64)))
    freqs = np.fft.rfftfreq(signal.size, d=1.0 / sample_rate)
    return float(freqs[int(np.argmax(spectrum))])


class TestWaveGenerators:
    def test_sine_wave_bounds_dtype_length_and_frequency(self) -> None:
        wave = generate_sine_wave(440.0, 200.0, sample_rate=DEFAULT_SAMPLE_RATE)

        assert wave.dtype == np.float32
        assert wave.ndim == 1
        assert wave.size == int(round(DEFAULT_SAMPLE_RATE * 0.2))
        assert np.all(np.isfinite(wave))
        assert float(np.min(wave)) >= -1.0
        assert float(np.max(wave)) <= 1.0
        # RMS of a full-scale sine wave is 1 / sqrt(2) ~= 0.7071
        rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
        assert rms == pytest.approx(1.0 / np.sqrt(2.0), abs=0.02)
        assert _dominant_frequency_hz(wave, DEFAULT_SAMPLE_RATE) == pytest.approx(440.0, abs=6.0)

    def test_triangle_wave_bounds_rms_and_frequency(self) -> None:
        wave = generate_triangle_wave(220.0, 250.0, sample_rate=DEFAULT_SAMPLE_RATE)

        assert wave.dtype == np.float32
        assert wave.size == int(round(DEFAULT_SAMPLE_RATE * 0.25))
        assert np.all(np.isfinite(wave))
        assert float(np.min(wave)) >= -1.0
        assert float(np.max(wave)) <= 1.0
        assert float(np.max(np.abs(wave))) > 0.98
        # RMS of a full-scale triangle wave is 1 / sqrt(3) ~= 0.5774
        rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
        assert rms == pytest.approx(1.0 / np.sqrt(3.0), abs=0.02)
        assert _dominant_frequency_hz(wave, DEFAULT_SAMPLE_RATE) == pytest.approx(220.0, abs=5.0)

    def test_zero_duration_returns_empty_array(self) -> None:
        assert generate_sine_wave(440.0, 0.0).size == 0
        assert generate_triangle_wave(440.0, 0.0).size == 0

    @pytest.mark.parametrize(
        ("freq", "duration", "sr"),
        [
            (0.0, 100.0, 44100),
            (-220.0, 100.0, 44100),
            (440.0, -5.0, 44100),
            (440.0, 100.0, 0),
        ],
    )
    def test_invalid_wave_params_raise(self, freq: float, duration: float, sr: int) -> None:
        with pytest.raises(ValueError):
            generate_sine_wave(freq, duration, sample_rate=sr)
        with pytest.raises(ValueError):
            generate_triangle_wave(freq, duration, sample_rate=sr)


class TestADSREnvelope:
    def test_envelope_shape_attack_decay_sustain_release(self) -> None:
        sr = 1000  # 1 sample == 1 ms for exact index inspection
        adsr = ADSR(attack_ms=20.0, decay_ms=30.0, sustain_level=0.4, release_ms=50.0)
        env = generate_adsr_envelope(200, sample_rate=sr, adsr=adsr)

        assert env.dtype == np.float32
        assert env.size == 200
        assert float(np.min(env)) >= 0.0
        assert float(np.max(env)) <= 1.0
        # Starts at 0 and rises through attack
        assert env[0] == pytest.approx(0.0, abs=1e-6)
        assert env[10] == pytest.approx(0.5, abs=0.05)
        # Reaches peak 1.0 at start of decay
        assert env[20] == pytest.approx(1.0, abs=1e-5)
        # Holds sustain level in the middle
        assert env[100] == pytest.approx(0.4, abs=1e-5)
        # Fades cleanly to exact 0.0 on the final sample
        assert env[-1] == pytest.approx(0.0, abs=1e-6)

    def test_short_duration_scales_envelope_without_truncation(self) -> None:
        sr = 1000
        adsr = ADSR(attack_ms=50.0, decay_ms=50.0, sustain_level=0.5, release_ms=100.0)
        env = generate_adsr_envelope(40, sample_rate=sr, adsr=adsr)

        assert env.size == 40
        assert float(np.min(env)) >= 0.0
        assert float(np.max(env)) <= 1.0
        assert env[0] == pytest.approx(0.0, abs=1e-6)
        assert env[-1] == pytest.approx(0.0, abs=1e-6)
        assert float(np.max(env)) > 0.8

    def test_zero_samples_returns_empty_envelope(self) -> None:
        env = generate_adsr_envelope(0)
        assert env.size == 0
        assert env.dtype == np.float32

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"attack_ms": -1.0},
            {"decay_ms": -1.0},
            {"release_ms": -1.0},
            {"sustain_level": -0.1},
            {"sustain_level": 1.1},
        ],
    )
    def test_invalid_adsr_raises(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError):
            ADSR(**kwargs)


class TestSynthesizers:
    @pytest.mark.parametrize("waveform", ["sine", "triangle"])
    def test_synthesize_tone_never_clips_even_at_high_gain(self, waveform: str) -> None:
        buf = synthesize_tone(
            440.0,
            100.0,
            waveform=waveform,  # type: ignore[arg-type]
            gain=5.0,
        )

        assert buf.dtype == np.float32
        assert np.all(np.isfinite(buf))
        assert float(np.min(buf)) >= -1.0
        assert float(np.max(buf)) <= 1.0
        # Ends at silence due to ADSR release
        assert abs(float(buf[-1])) < 1e-5

    def test_synthesize_tone_zero_gain_is_silent(self) -> None:
        buf = synthesize_tone(440.0, 50.0, gain=0.0)
        assert buf.size == int(round(DEFAULT_SAMPLE_RATE * 0.05))
        assert np.all(buf == 0.0)

    def test_synthesize_chord_never_clips_and_contains_constituent_pitches(self) -> None:
        freqs = (220.0, 261.63, 329.63)
        buf = synthesize_chord(
            freqs,
            300.0,
            waveform="sine",
            gain=0.8,
            sample_rate=DEFAULT_SAMPLE_RATE,
        )

        assert buf.dtype == np.float32
        assert np.all(np.isfinite(buf))
        assert float(np.min(buf)) >= -1.0
        assert float(np.max(buf)) <= 1.0

        spectrum = np.abs(np.fft.rfft(buf.astype(np.float64)))
        bin_freqs = np.fft.rfftfreq(buf.size, d=1.0 / DEFAULT_SAMPLE_RATE)
        noise_floor = float(np.median(spectrum))
        for target in freqs:
            mask = np.abs(bin_freqs - target) <= 10.0
            assert float(np.max(spectrum[mask])) > noise_floor * 50.0

    def test_synthesize_chord_many_voices_high_gain_stays_within_bounds(self) -> None:
        dense_chord = [110.0 * (i + 1) for i in range(8)]
        buf = synthesize_chord(dense_chord, 120.0, waveform="triangle", gain=10.0)

        assert np.all(np.isfinite(buf))
        assert float(np.min(buf)) >= -1.0
        assert float(np.max(buf)) <= 1.0

    def test_synthesize_chord_empty_frequencies_raises(self) -> None:
        with pytest.raises(ValueError):
            synthesize_chord([], 100.0)

    def test_synthesize_event_for_matched_log_kinds(self) -> None:
        matcher = RuleMatcher(profile="ambient")
        samples = [
            "INFO server started on port 8080",
            "WARN connection pool at 85% capacity",
            "ERROR NullPointerException in worker thread",
        ]
        for line in samples:
            event = matcher.match(line)
            assert event is not None
            buf = synthesize_event(event, master_volume=0.8)
            assert buf.dtype == np.float32
            assert buf.size > 0
            assert np.all(np.isfinite(buf))
            assert float(np.min(buf)) >= -1.0
            assert float(np.max(buf)) <= 1.0
            assert abs(float(buf[-1])) < 1e-5

    def test_synthesize_event_respects_master_volume(self) -> None:
        event = SoundEvent("normal", 440.0, 50.0, 0.4)
        silent = synthesize_event(event, master_volume=0.0)
        half = synthesize_event(event, master_volume=0.5)
        full = synthesize_event(event, master_volume=1.0)
        overdriven = synthesize_event(event, master_volume=20.0)

        assert np.all(silent == 0.0)
        assert float(np.max(np.abs(half))) == pytest.approx(
            float(np.max(np.abs(full))) * 0.5, rel=0.02
        )
        assert float(np.min(overdriven)) >= -1.0
        assert float(np.max(overdriven)) <= 1.0

    def test_soft_limit_preserves_quiet_and_bounds_loud(self) -> None:
        quiet = np.array([-0.5, 0.0, 0.25, 0.8], dtype=np.float32)
        np.testing.assert_allclose(soft_limit(quiet), quiet, atol=1e-6)

        loud = np.array([-10.0, -2.0, 0.0, 2.0, 10.0], dtype=np.float32)
        limited = soft_limit(loud)
        assert float(np.min(limited)) >= -1.0
        assert float(np.max(limited)) <= 1.0
        assert limited[0] < limited[1] < limited[2] < limited[3] < limited[4]

    def test_square_wave_bounds_and_higher_rms_than_sine(self) -> None:
        sq = generate_square_wave(220.0, 100.0)
        sine = generate_sine_wave(220.0, 100.0)
        assert sq.dtype == np.float32
        assert float(np.min(sq)) >= -1.0
        assert float(np.max(sq)) <= 1.0
        sq_rms = float(np.sqrt(np.mean(sq.astype(np.float64) ** 2)))
        sine_rms = float(np.sqrt(np.mean(sine.astype(np.float64) ** 2)))
        assert sq_rms > sine_rms

    def test_quantize_frequency_snaps_to_scale(self) -> None:
        assert quantize_frequency(451.23, "none") == pytest.approx(451.23)
        # 451 Hz is between A4 (440, in C pentatonic) and C5 (523.25)
        assert quantize_frequency(451.0, "pentatonic") == pytest.approx(440.0, abs=0.5)
        # 493.88 Hz (B4) is NOT in C pentatonic; nearest pentatonic note is C5 (523.25)
        assert quantize_frequency(493.88, "pentatonic") == pytest.approx(523.25, abs=0.5)
        with pytest.raises(ValueError):
            quantize_frequency(440.0, "dorian")  # type: ignore[arg-type]

    def test_ambient_reverb_adds_tail_and_stays_bounded(self) -> None:
        dry = synthesize_tone(440.0, 60.0, gain=0.8)
        wet = apply_ambient_reverb(dry, amount=0.5)
        assert wet.size > dry.size
        assert float(np.min(wet)) >= -1.0
        assert float(np.max(wet)) <= 1.0
        assert abs(float(wet[-1])) < 1e-4

    def test_pan_mono_to_stereo_left_center_right(self) -> None:
        mono = generate_sine_wave(440.0, 50.0)
        left = pan_mono_to_stereo(mono, pan=-1.0)
        center = pan_mono_to_stereo(mono, pan=0.0)
        right = pan_mono_to_stereo(mono, pan=1.0)

        assert left.shape == (mono.size, 2)
        assert float(np.max(np.abs(left[:, 0]))) > 0.9
        assert float(np.max(np.abs(left[:, 1]))) < 1e-5
        assert float(np.max(np.abs(right[:, 0]))) < 1e-5
        assert float(np.max(np.abs(right[:, 1]))) > 0.9
        assert float(np.max(np.abs(center[:, 0]))) == pytest.approx(
            float(np.max(np.abs(center[:, 1]))), abs=1e-5
        )

    def test_synthesize_event_uses_lru_cache(self) -> None:
        clear_synth_cache()
        ev = SoundEvent("normal", 523.25, 35.0, 0.12)
        first = synthesize_event(ev, master_volume=0.6, scale="pentatonic", reverb=0.2)
        second = synthesize_event(ev, master_volume=0.6, scale="pentatonic", reverb=0.2)
        assert first is second
        info = synth_cache_info()
        assert info.hits >= 1  # type: ignore[attr-defined]
