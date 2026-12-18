"""Unit tests for non-blocking audio mixing, playback fallback, and WAV export."""

from __future__ import annotations

import io
import sys
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from log_sonifier.player import (
    AudioMixer,
    AudioPlayer,
    StreamingWavWriter,
    list_audio_devices,
    write_wav_timeline,
)
from log_sonifier.rules import PRIORITY_ERROR, PRIORITY_NORMAL, SoundEvent
from log_sonifier.synth import DEFAULT_SAMPLE_RATE, synthesize_tone


class TestAudioMixer:
    def test_mixes_multiple_voices_without_clipping_and_retires_finished(self) -> None:
        mixer = AudioMixer(max_voices=8)
        for _ in range(6):
            mixer.add(np.full(100, 0.5, dtype=np.float32), priority=PRIORITY_NORMAL)

        assert mixer.active_voice_count == 6
        chunk1 = mixer.read(60)
        assert chunk1.dtype == np.float32
        assert chunk1.size == 60
        assert float(np.max(chunk1)) <= 1.0
        assert float(np.min(chunk1)) >= -1.0
        assert float(np.max(chunk1)) > 0.9
        assert mixer.active_voice_count == 6

        chunk2 = mixer.read(60)
        assert chunk2.size == 60
        # First 40 samples active, remaining 20 samples silence
        assert float(np.max(np.abs(chunk2[:40]))) > 0.5
        assert np.all(chunk2[40:] == 0.0)
        assert mixer.active_voice_count == 0

    def test_voice_stealing_prefers_higher_priority(self) -> None:
        mixer = AudioMixer(max_voices=2)
        mixer.add(np.full(50, 0.1, dtype=np.float32), priority=PRIORITY_NORMAL)
        mixer.add(np.full(50, 0.1, dtype=np.float32), priority=PRIORITY_NORMAL)
        # Higher priority ERROR voice must evict one normal voice.
        mixer.add(np.full(50, 0.8, dtype=np.float32), priority=PRIORITY_ERROR)

        assert mixer.active_voice_count == 2
        out = mixer.read(10)
        # 0.1 + 0.8 = 0.9 -> proves the 0.8 voice replaced one 0.1 voice.
        assert float(out[0]) == pytest.approx(0.9, abs=0.05)


class TestAudioPlayer:
    def test_submit_is_non_blocking_under_1000_event_burst(self) -> None:
        event = SoundEvent("normal", 523.25, 35.0, 0.12)
        player = AudioPlayer(enable_audio=False, queue_size=32)
        player.start()
        try:
            t0 = time.perf_counter()
            for _ in range(1000):
                player.submit(event)
            elapsed_s = time.perf_counter() - t0
            # Enqueuing 1000 events must never block the caller loop.
            assert elapsed_s < 0.25
        finally:
            player.stop(drain=False)

    def test_error_event_preempts_full_queue(self) -> None:
        # Don't start worker thread so queue stays deterministically full.
        player = AudioPlayer(enable_audio=False, queue_size=2)
        normal = SoundEvent("normal", 440.0, 30.0, 0.1, priority=PRIORITY_NORMAL)
        error = SoundEvent("error", 220.0, 200.0, 0.4, priority=PRIORITY_ERROR)

        assert player.submit(normal) is True
        assert player.submit(normal) is True
        # Normal event dropped when queue is full.
        assert player.submit(normal) is False
        # ERROR event evicts one queued normal item and succeeds.
        assert player.submit(error) is True
        assert player.dropped_events >= 2

    def test_headless_audio_device_failure_degrades_gracefully(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_sd = types.ModuleType("sounddevice")

        def _failing_stream(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("No default output device")

        fake_sd.OutputStream = _failing_stream  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
        stderr = io.StringIO()

        with AudioPlayer(enable_audio=True, err_stream=stderr) as player:
            assert player.audio_available is False
            assert player.audio_error is not None
            assert "No default output device" in stderr.getvalue()
            assert player.submit(SoundEvent("error", 220.0, 100.0, 0.4)) is True

    def test_record_wav_without_audio_device_creates_valid_pcm_wav(
        self, tmp_path: Path
    ) -> None:
        wav_path = tmp_path / "demo.wav"
        t = 0.0

        def fake_clock() -> float:
            return t

        player = AudioPlayer(
            volume=0.8,
            sample_rate=22050,
            record_path=wav_path,
            enable_audio=False,
            clock=fake_clock,
        )
        player.start()
        player.submit(SoundEvent("normal", 523.25, 40.0, 0.3))
        t = 0.1
        player.submit(
            SoundEvent(
                "error",
                220.0,
                150.0,
                0.5,
                waveform="triangle",
                priority=PRIORITY_ERROR,
                chord_pitches_hz=(261.63, 329.63),
            )
        )
        out = player.stop(drain=True)

        assert out == wav_path
        assert wav_path.exists()
        assert player.synthesized_events == 2

        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 22050
            frames = wf.readframes(wf.getnframes())
            samples = np.frombuffer(frames, dtype="<i2")
            assert samples.size >= int(22050 * 0.24) * 2
            assert int(np.max(np.abs(samples))) > 500

    def test_write_wav_timeline_handles_empty_clips(self, tmp_path: Path) -> None:
        wav_path = write_wav_timeline(tmp_path / "empty.wav", [], sample_rate=DEFAULT_SAMPLE_RATE)
        assert wav_path.exists()
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnframes() == 0

    def test_write_wav_timeline_mixes_overlapping_clips_without_overflow(
        self, tmp_path: Path
    ) -> None:
        loud_clip = synthesize_tone(440.0, 100.0, gain=1.0, sample_rate=16000)
        wav_path = write_wav_timeline(
            tmp_path / "overlap.wav",
            [(0.0, loud_clip), (0.01, loud_clip), (0.02, loud_clip)],
            sample_rate=16000,
        )
        with wave.open(str(wav_path), "rb") as wf:
            samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            assert samples.size > 0
            assert int(np.max(samples)) <= 32767
            assert int(np.min(samples)) >= -32767

    def test_stereo_mixer_pans_channels_and_stays_bounded(self) -> None:
        mixer = AudioMixer(max_voices=4, channels=2)
        mixer.add(np.full(50, 0.6, dtype=np.float32), pan=-1.0)
        chunk = mixer.read(50)
        assert chunk.shape == (50, 2)
        assert float(np.mean(chunk[:, 0])) > 0.5
        assert float(np.max(np.abs(chunk[:, 1]))) < 1e-5

    def test_streaming_wav_writer_flushes_incrementally(self, tmp_path: Path) -> None:
        out = tmp_path / "stream.wav"
        writer = StreamingWavWriter(out, sample_rate=8000, channels=2)
        clip = synthesize_tone(440.0, 50.0, gain=0.6, sample_rate=8000)
        writer.add_clip(0.0, clip, pan=-0.5)
        writer.add_clip(0.5, clip, pan=0.5)
        writer.close()

        with wave.open(str(out), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getnframes() >= int(8000 * 0.54)

    def test_runtime_mute_volume_and_idle_alert(self) -> None:
        now = 0.0

        def clock() -> float:
            return now

        player = AudioPlayer(
            volume=0.5,
            enable_audio=False,
            idle_alert_s=1.0,
            clock=clock,
        )
        assert player.toggle_mute() is True
        assert player.muted is True
        assert player.toggle_mute() is False
        assert player.adjust_volume(0.25) == pytest.approx(0.75)
        assert player.adjust_volume(5.0) == pytest.approx(2.0)
        assert player.adjust_volume(-5.0) == pytest.approx(0.0)

        player._started_at = 0.0
        player._last_activity_at = 0.0
        now = 0.5
        player._check_idle_alert()
        assert player.idle_alerts_emitted == 0
        now = 1.1
        player._check_idle_alert()
        assert player.idle_alerts_emitted == 1
        # Activity resets idle alert timer.
        player.notify_activity()
        now = 1.5
        player._check_idle_alert()
        assert player.idle_alerts_emitted == 1

    def test_list_audio_devices_handles_backend_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_sd = types.ModuleType("sounddevice")

        def _broken() -> None:
            raise RuntimeError("PortAudio broken")

        fake_sd.query_devices = _broken  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
        assert list_audio_devices() == []
