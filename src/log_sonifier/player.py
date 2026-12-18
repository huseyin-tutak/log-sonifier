"""Non-blocking background audio mixer, sounddevice output, and WAV recorder."""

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

from log_sonifier.rules import PRIORITY_ERROR, SoundEvent
from log_sonifier.synth import (
    DEFAULT_SAMPLE_RATE,
    Float32Array,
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


class AudioMixer:
    """Thread-safe polyphonic float32 mixer with soft-limiting and priority voice stealing."""

    def __init__(self, *, max_voices: int = 16) -> None:
        if max_voices <= 0:
            raise ValueError(f"max_voices must be positive, got {max_voices}")
        self.max_voices = max_voices
        self._voices: list[_ActiveVoice] = []
        self._lock = threading.Lock()

    @property
    def active_voice_count(self) -> int:
        with self._lock:
            return len(self._voices)

    def add(self, samples: Float32Array, *, priority: int = 0) -> None:
        """Add a mono ``float32`` buffer to the active voice pool."""
        if samples.size == 0:
            return
        buf = np.asarray(samples, dtype=np.float32)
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
        """Render and advance ``frames`` mono samples in ``[-1.0, 1.0]``."""
        if frames <= 0:
            return np.empty(0, dtype=np.float32)

        mix = np.zeros(frames, dtype=np.float64)
        with self._lock:
            remaining: list[_ActiveVoice] = []
            for voice in self._voices:
                avail = voice.samples.size - voice.offset
                if avail <= 0:
                    continue
                n = min(frames, avail)
                mix[:n] += voice.samples[voice.offset : voice.offset + n].astype(
                    np.float64
                )
                voice.offset += n
                if voice.offset < voice.samples.size:
                    remaining.append(voice)
            self._voices = remaining

        return soft_limit(mix.astype(np.float32))

    def clear(self) -> None:
        with self._lock:
            self._voices.clear()


def write_wav_timeline(
    path: str | Path,
    recorded_clips: list[tuple[float, Float32Array]],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> Path:
    """Mix timestamped mono ``float32`` clips onto a timeline and write 16-bit PCM WAV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not recorded_clips:
        pcm = np.zeros(0, dtype=np.int16)
    else:
        total_samples = 0
        placements: list[tuple[int, Float32Array]] = []
        for offset_s, clip in recorded_clips:
            if clip.size == 0:
                continue
            start_idx = max(0, int(round(offset_s * sample_rate)))
            end_idx = start_idx + clip.size
            if end_idx > total_samples:
                total_samples = end_idx
            placements.append((start_idx, clip))

        timeline = np.zeros(total_samples, dtype=np.float64)
        for start_idx, clip in placements:
            end_idx = start_idx + clip.size
            timeline[start_idx:end_idx] += clip.astype(np.float64)

        limited = soft_limit(timeline.astype(np.float32))
        pcm = np.round(np.clip(limited, -1.0, 1.0) * 32767.0).astype("<i2")

    with wave.open(str(out_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit signed PCM
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())

    return out_path


class AudioPlayer:
    """Non-blocking audio worker that synthesizes and plays events on a background thread.

    - ``submit(event)`` never blocks the caller thread.
    - When the internal queue is full, high-priority ERROR events evict an older queued item.
    - Headless / missing audio device environments degrade gracefully without raising.
    - Optional ``record_path`` exports a clean 16-bit PCM WAV even when live audio is disabled.
    """

    def __init__(
        self,
        *,
        volume: float = 0.6,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        blocksize: int = 1024,
        queue_size: int = 64,
        max_voices: int = 16,
        record_path: str | Path | None = None,
        enable_audio: bool = True,
        err_stream: TextIO | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if volume < 0:
            raise ValueError(f"volume must be non-negative, got {volume}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if queue_size <= 0:
            raise ValueError(f"queue_size must be positive, got {queue_size}")

        self.volume = float(volume)
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self.record_path = Path(record_path) if record_path is not None else None
        self.enable_audio = enable_audio
        self._err_stream = err_stream if err_stream is not None else sys.stderr
        self._clock = clock

        self.mixer = AudioMixer(max_voices=max_voices)
        self._queue: queue.Queue[tuple[float, SoundEvent] | None] = queue.Queue(
            maxsize=queue_size
        )
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._stream: _AudioStream | None = None

        self._started_at: float | None = None
        self._recorded_clips: list[tuple[float, Float32Array]] = []
        self._record_lock = threading.Lock()

        self.audio_available: bool = False
        self.audio_error: str | None = None
        self.dropped_events: int = 0
        self.synthesized_events: int = 0

    def start(self) -> None:
        """Start the background synthesis thread and open the sounddevice stream if enabled."""
        if self._worker is not None and self._worker.is_alive():
            return

        self._stop_event.clear()
        self._started_at = self._clock()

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

        def _callback(
            outdata: NDArray[np.float32],
            frames: int,
            _time_info: object,
            _status: object,
        ) -> None:
            outdata[:, 0] = self.mixer.read(frames)

        try:
            stream: _AudioStream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.blocksize,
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
        offset_s = max(0.0, now - self._started_at)
        item = (offset_s, event)

        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            if event.priority >= PRIORITY_ERROR:
                # Evict one older queued item so ERROR alerts preempt normal backlog.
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

    def _run_worker(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue

            if item is None:
                self._queue.task_done()
                break

            offset_s, event = item
            try:
                samples = synthesize_event(
                    event,
                    master_volume=self.volume,
                    sample_rate=self.sample_rate,
                )
                self.synthesized_events += 1
                if self.audio_available:
                    self.mixer.add(samples, priority=event.priority)
                if self.record_path is not None:
                    with self._record_lock:
                        self._recorded_clips.append((offset_s, samples))
            finally:
                self._queue.task_done()

    def stop(self, *, drain: bool = True, drain_timeout_s: float = 0.5) -> Path | None:
        """Stop the background worker, close the audio stream, and flush any WAV recording."""
        worker = self._worker
        if worker is not None:
            if drain:
                # Signal graceful exit after queued items finish processing.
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

        if self.record_path is not None:
            with self._record_lock:
                clips = list(self._recorded_clips)
            return write_wav_timeline(
                self.record_path,
                clips,
                sample_rate=self.sample_rate,
            )

        return None

    def __enter__(self) -> AudioPlayer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop(drain=True)
