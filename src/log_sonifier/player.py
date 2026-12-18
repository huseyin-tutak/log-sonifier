"""Non-blocking stereo audio mixer, sounddevice output, streaming WAV, and idle monitor."""

from __future__ import annotations

import queue
import sys
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO

import numpy as np
from numpy.typing import NDArray

from log_sonifier.rules import PRIORITY_ERROR, PRIORITY_WARN, SoundEvent
from log_sonifier.synth import (
    DEFAULT_SAMPLE_RATE,
    Float32Array,
    ScaleName,
    pan_mono_to_stereo,
    soft_limit,
    synthesize_event,
)


class _AudioStream(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...


@dataclass(slots=True)
class _ActiveVoice:
    samples: Float32Array
    priority: int
    offset: int = 0


def list_audio_devices() -> list[dict[str, object]]:
    """Return available output audio devices from ``sounddevice`` (empty if unavailable)."""
    try:
        import sounddevice as sd

        raw_devices = sd.query_devices()
        default_out = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else None
    except Exception:
        return []

    outputs: list[dict[str, object]] = []
    for idx, dev in enumerate(raw_devices):
        max_out = int(dev.get("max_output_channels", 0))
        if max_out <= 0:
            continue
        outputs.append(
            {
                "id": idx,
                "name": str(dev.get("name", f"Device {idx}")),
                "channels": max_out,
                "default_samplerate": float(dev.get("default_samplerate", DEFAULT_SAMPLE_RATE)),
                "is_default": idx == default_out,
            }
        )
    return outputs


class AudioMixer:
    """Thread-safe polyphonic float32 mixer supporting mono (1ch) or stereo (2ch) output."""

    def __init__(self, *, max_voices: int = 16, channels: int = 1) -> None:
        if max_voices <= 0:
            raise ValueError(f"max_voices must be positive, got {max_voices}")
        if channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {channels}")
        self.max_voices = max_voices
        self.channels = channels
        self._voices: list[_ActiveVoice] = []
        self._lock = threading.Lock()

    @property
    def active_voice_count(self) -> int:
        with self._lock:
            return len(self._voices)

    def add(
        self,
        samples: Float32Array,
        *,
        priority: int = 0,
        pan: float = 0.0,
    ) -> None:
        """Add a mono or stereo ``float32`` buffer to the active voice pool."""
        if samples.size == 0:
            return
        arr = np.asarray(samples, dtype=np.float32)
        if self.channels == 2:
            buf = pan_mono_to_stereo(arr, pan=pan) if arr.ndim == 1 else arr
        else:
            buf = arr.mean(axis=1).astype(np.float32) if arr.ndim == 2 else arr

        with self._lock:
            if len(self._voices) >= self.max_voices:
                # Evict lowest-priority (oldest on ties) voice when incoming has >= priority.
                victim_idx = min(
                    range(len(self._voices)),
                    key=lambda i: (self._voices[i].priority, i),
                )
                if priority >= self._voices[victim_idx].priority:
                    self._voices.pop(victim_idx)
                else:
                    return
            self._voices.append(_ActiveVoice(samples=buf, priority=priority))

    def read(self, frames: int) -> Float32Array:
        """Render and advance ``frames`` samples in ``[-1.0, 1.0]``."""
        if frames <= 0:
            return (
                np.empty((0, 2), dtype=np.float32)
                if self.channels == 2
                else np.empty(0, dtype=np.float32)
            )

        mix: NDArray[np.float64] = (
            np.zeros((frames, 2), dtype=np.float64)
            if self.channels == 2
            else np.zeros(frames, dtype=np.float64)
        )
        with self._lock:
            remaining: list[_ActiveVoice] = []
            for voice in self._voices:
                total_len = voice.samples.shape[0]
                avail = total_len - voice.offset
                if avail <= 0:
                    continue
                n = min(frames, avail)
                mix[:n] += voice.samples[voice.offset : voice.offset + n].astype(np.float64)
                voice.offset += n
                if voice.offset < total_len:
                    remaining.append(voice)
            self._voices = remaining

        return soft_limit(mix.astype(np.float32))

    def clear(self) -> None:
        with self._lock:
            self._voices.clear()


class StreamingWavWriter:
    """Bounded-memory streaming 16-bit PCM WAV writer for long-running sessions.

    Overlays timestamped clips onto a sliding tail buffer and flushes completed frames
    incrementally to disk so RAM stays O(longest clip) even over multi-hour recordings.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = 2,
    ) -> None:
        if channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {channels}")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate
        self.channels = channels
        self._wav = wave.open(str(self.path), "wb")
        self._wav.setnchannels(channels)
        self._wav.setsampwidth(2)
        self._wav.setframerate(sample_rate)

        self._cursor: int = 0
        self._buffer: NDArray[np.float64] = (
            np.zeros((0, channels), dtype=np.float64)
            if channels == 2
            else np.zeros(0, dtype=np.float64)
        )
        self._closed: bool = False
        self._lock = threading.Lock()

    def _write_chunk(self, arr: NDArray[np.float64]) -> None:
        if arr.shape[0] == 0:
            return
        limited = soft_limit(arr.astype(np.float32))
        pcm = np.round(np.clip(limited, -1.0, 1.0) * 32767.0).astype("<i2")
        self._wav.writeframes(pcm.tobytes())

    def _flush_up_to(self, target_sample: int) -> None:
        if target_sample <= self._cursor:
            return
        advance = target_sample - self._cursor
        buf_len = self._buffer.shape[0]

        if advance <= buf_len:
            self._write_chunk(self._buffer[:advance])
            self._buffer = self._buffer[advance:].copy()
        else:
            if buf_len > 0:
                self._write_chunk(self._buffer)
            silence_frames = advance - buf_len
            # Write silence in bounded chunks to avoid large transient allocations.
            chunk_size = self.sample_rate
            while silence_frames > 0:
                n = min(silence_frames, chunk_size)
                zeros = np.zeros(n * self.channels, dtype="<i2")
                self._wav.writeframes(zeros.tobytes())
                silence_frames -= n
            self._buffer = (
                np.zeros((0, self.channels), dtype=np.float64)
                if self.channels == 2
                else np.zeros(0, dtype=np.float64)
            )
        self._cursor = target_sample

    def add_clip(self, offset_s: float, clip: Float32Array, *, pan: float = 0.0) -> None:
        """Overlay a clip at ``offset_s`` seconds and flush earlier completed frames to disk."""
        if clip.size == 0:
            return
        arr = np.asarray(clip, dtype=np.float32)
        if self.channels == 2:
            prepared = pan_mono_to_stereo(arr, pan=pan) if arr.ndim == 1 else arr
        else:
            prepared = arr.mean(axis=1).astype(np.float32) if arr.ndim == 2 else arr

        with self._lock:
            if self._closed:
                return
            start_idx = max(self._cursor, int(round(max(0.0, offset_s) * self.sample_rate)))
            if start_idx > self._cursor:
                self._flush_up_to(start_idx)

            rel_start = start_idx - self._cursor
            needed_len = rel_start + prepared.shape[0]
            if needed_len > self._buffer.shape[0]:
                pad = needed_len - self._buffer.shape[0]
                extension = (
                    np.zeros((pad, self.channels), dtype=np.float64)
                    if self.channels == 2
                    else np.zeros(pad, dtype=np.float64)
                )
                self._buffer = np.concatenate((self._buffer, extension), axis=0)

            self._buffer[rel_start:needed_len] += prepared.astype(np.float64)

    def close(self) -> Path:
        """Flush remaining tail audio and close the WAV file."""
        with self._lock:
            if not self._closed:
                if self._buffer.shape[0] > 0:
                    self._write_chunk(self._buffer)
                    self._cursor += self._buffer.shape[0]
                    self._buffer = (
                        np.zeros((0, self.channels), dtype=np.float64)
                        if self.channels == 2
                        else np.zeros(0, dtype=np.float64)
                    )
                self._wav.close()
                self._closed = True
        return self.path


def write_wav_timeline(
    path: str | Path,
    recorded_clips: list[tuple[float, Float32Array]],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = 1,
) -> Path:
    """Mix timestamped mono or stereo ``float32`` clips onto a timeline and write 16-bit PCM WAV."""
    ordered = sorted(recorded_clips, key=lambda item: item[0])
    writer = StreamingWavWriter(path, sample_rate=sample_rate, channels=channels)
    try:
        for offset_s, clip in ordered:
            writer.add_clip(offset_s, clip)
    finally:
        out_path = writer.close()
    return out_path


def _build_idle_alert_event() -> SoundEvent:
    """Soft, unmistakable two-note ambient chime when log flow stalls."""
    return SoundEvent(
        kind="idle",
        pitch_hz=392.0,  # G4
        chord_pitches_hz=(587.33,),  # D5 open fifth
        duration_ms=280.0,
        gain=0.32,
        waveform="sine",
        priority=PRIORITY_WARN,
        pan=0.0,
    )


class AudioPlayer:
    """Non-blocking stereo audio worker with streaming WAV recording and idle detection.

    - ``submit(event)`` never blocks the caller thread.
    - When the internal queue is full, high-priority ERROR events evict an older queued item.
    - Headless / missing audio device environments degrade gracefully without raising.
    - Optional ``record_path`` streams 16-bit PCM WAV directly to disk with O(1) RAM.
    - Optional ``idle_alert_s`` plays a gentle reminder if log activity stalls.
    """

    def __init__(
        self,
        *,
        volume: float = 0.6,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = 2,
        blocksize: int = 1024,
        queue_size: int = 64,
        max_voices: int = 16,
        device: int | str | None = None,
        scale: ScaleName = "none",
        reverb: float = 0.2,
        idle_alert_s: float | None = None,
        record_path: str | Path | None = None,
        enable_audio: bool = True,
        err_stream: TextIO | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if volume < 0:
            raise ValueError(f"volume must be non-negative, got {volume}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if channels not in (1, 2):
            raise ValueError(f"channels must be 1 or 2, got {channels}")
        if queue_size <= 0:
            raise ValueError(f"queue_size must be positive, got {queue_size}")
        if not (0.0 <= reverb <= 1.0):
            raise ValueError(f"reverb must be in [0.0, 1.0], got {reverb}")
        if idle_alert_s is not None and idle_alert_s <= 0:
            raise ValueError(f"idle_alert_s must be positive, got {idle_alert_s}")

        self._volume = float(volume)
        self._muted = False
        self._state_lock = threading.Lock()
        self.sample_rate = sample_rate
        self.channels = channels
        self.blocksize = blocksize
        self.device = device
        self.scale: ScaleName = scale
        self.reverb = float(reverb)
        self.idle_alert_s = idle_alert_s
        self.record_path = Path(record_path) if record_path is not None else None
        self.enable_audio = enable_audio
        self._err_stream = err_stream if err_stream is not None else sys.stderr
        self._clock = clock

        self.mixer = AudioMixer(max_voices=max_voices, channels=channels)
        self._queue: queue.Queue[tuple[float, SoundEvent] | None] = queue.Queue(
            maxsize=queue_size
        )
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._stream: _AudioStream | None = None
        self._wav_writer: StreamingWavWriter | None = None

        self._started_at: float | None = None
        self._last_activity_at: float | None = None
        self._last_idle_alert_at: float | None = None

        self.audio_available: bool = False
        self.audio_error: str | None = None
        self.dropped_events: int = 0
        self.synthesized_events: int = 0
        self.idle_alerts_emitted: int = 0

    @property
    def volume(self) -> float:
        with self._state_lock:
            return self._volume

    @property
    def muted(self) -> bool:
        with self._state_lock:
            return self._muted

    def toggle_mute(self) -> bool:
        """Toggle mute state at runtime and return the new state."""
        with self._state_lock:
            self._muted = not self._muted
            return self._muted

    def adjust_volume(self, delta: float) -> float:
        """Adjust master volume safely within ``[0.0, 2.0]`` and return the new value."""
        with self._state_lock:
            self._volume = round(min(2.0, max(0.0, self._volume + delta)), 2)
            return self._volume

    def notify_activity(self) -> None:
        """Reset the idle dead-man's timer when any log line arrives."""
        now = self._clock()
        self._last_activity_at = now
        self._last_idle_alert_at = None

    def start(self) -> None:
        """Start the background synthesis thread, WAV stream, and sounddevice output."""
        if self._worker is not None and self._worker.is_alive():
            return

        self._stop_event.clear()
        now = self._clock()
        self._started_at = now
        self._last_activity_at = now

        if self.record_path is not None:
            self._wav_writer = StreamingWavWriter(
                self.record_path,
                sample_rate=self.sample_rate,
                channels=self.channels,
            )

        if self.enable_audio:
            self._open_audio_stream()

        self._worker = threading.Thread(
            target=self._run_worker,
            name="log-sonifier-audio",
            daemon=True,
        )
        self._worker.start()

    def _open_audio_stream(self) -> None:
        try:
            import sounddevice as sd
        except Exception as exc:  # pragma: no cover - import failure in exotic envs
            self._handle_audio_init_error(f"sounddevice import failed: {exc}")
            return

        channels = self.channels

        def _callback(
            outdata: NDArray[np.float32],
            frames: int,
            _time_info: object,
            _status: object,
        ) -> None:
            rendered = self.mixer.read(frames)
            if channels == 2:
                outdata[:, :] = rendered
            else:
                outdata[:, 0] = rendered

        try:
            stream: _AudioStream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=channels,
                dtype="float32",
                blocksize=self.blocksize,
                device=self.device,
                callback=_callback,
            )
            stream.start()
            self._stream = stream
            self.audio_available = True
        except Exception as exc:
            self._handle_audio_init_error(str(exc))

    def _handle_audio_init_error(self, message: str) -> None:
        self.audio_available = False
        self.audio_error = message
        try:
            self._err_stream.write(
                f"[log-sonifier] Warning: audio output unavailable ({message}); "
                "continuing in silent pass-through mode.\n"
            )
            self._err_stream.flush()
        except Exception:
            pass

    def submit(self, event: SoundEvent) -> bool:
        """Enqueue an event without blocking. Returns ``True`` if accepted."""
        now = self._clock()
        if self._started_at is None:
            self._started_at = now
        self._last_activity_at = now
        self._last_idle_alert_at = None
        offset_s = max(0.0, now - self._started_at)
        item = (offset_s, event)

        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            if event.priority >= PRIORITY_ERROR:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                    self.dropped_events += 1
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(item)
                    return True
                except queue.Full:
                    self.dropped_events += 1
                    return False

            self.dropped_events += 1
            return False

    def _emit_synthesized(self, offset_s: float, event: SoundEvent) -> None:
        with self._state_lock:
            eff_volume = 0.0 if self._muted else self._volume

        samples = synthesize_event(
            event,
            master_volume=eff_volume,
            sample_rate=self.sample_rate,
            scale=self.scale,
            reverb=self.reverb,
        )
        self.synthesized_events += 1
        if self.audio_available and eff_volume > 0.0:
            self.mixer.add(samples, priority=event.priority, pan=event.pan)
        if self._wav_writer is not None:
            self._wav_writer.add_clip(offset_s, samples, pan=event.pan)

    def _check_idle_alert(self) -> None:
        if self.idle_alert_s is None or self._last_activity_at is None:
            return
        now = self._clock()
        reference = (
            self._last_idle_alert_at
            if self._last_idle_alert_at is not None
            else self._last_activity_at
        )
        if (now - reference) >= self.idle_alert_s:
            self._last_idle_alert_at = now
            self.idle_alerts_emitted += 1
            offset_s = max(0.0, now - (self._started_at or now))
            self._emit_synthesized(offset_s, _build_idle_alert_event())

    def _run_worker(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                self._check_idle_alert()
                continue

            if item is None:
                self._queue.task_done()
                break

            offset_s, event = item
            try:
                self._emit_synthesized(offset_s, event)
            finally:
                self._queue.task_done()

    def stop(self, *, drain: bool = True, drain_timeout_s: float = 0.5) -> Path | None:
        """Stop the background worker, close the audio stream, and flush any WAV recording."""
        worker = self._worker
        if worker is not None:
            if drain:
                try:
                    self._queue.put_nowait(None)
                except queue.Full:
                    self._stop_event.set()
                worker.join(timeout=max(0.2, drain_timeout_s + 0.5))
            else:
                self._stop_event.set()
                worker.join(timeout=0.5)

            if self.audio_available and drain and drain_timeout_s > 0:
                deadline = self._clock() + drain_timeout_s
                while self.mixer.active_voice_count > 0 and self._clock() < deadline:
                    time.sleep(0.02)

            self._worker = None

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
            self.audio_available = False

        if self._wav_writer is not None:
            out_path = self._wav_writer.close()
            self._wav_writer = None
            return out_path

        return None

    def __enter__(self) -> AudioPlayer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop(drain=True)
