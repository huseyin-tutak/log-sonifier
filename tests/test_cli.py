"""End-to-end tests for CLI pass-through, edge cases, and flags."""

from __future__ import annotations

import io
import sys
import threading
import time
import wave
from pathlib import Path

from log_sonifier.cli import follow_file, main
from log_sonifier.hotkeys import handle_hotkey
from log_sonifier.player import AudioPlayer
from log_sonifier.rules import RuleMatcher
from log_sonifier.throttle import EventThrottler


class _BinaryTextStream:
    """Minimal text-stream wrapper exposing a `.buffer` binary stream like sys.stdin/stdout."""

    def __init__(self, initial: bytes = b"") -> None:
        self.buffer = io.BytesIO(initial)

    def getvalue(self) -> bytes:
        return self.buffer.getvalue()


class TestCLI:
    def test_empty_stdin_exits_cleanly(self) -> None:
        stdin = io.StringIO("")
        stdout = io.StringIO()
        stderr = io.StringIO()

        code = main(["--no-audio"], stdin=stdin, stdout=stdout, stderr=stderr)
        assert code == 0
        assert stdout.getvalue() == ""

    def test_exact_passthrough_including_invalid_utf8_bytes(self) -> None:
        raw_input = (
            b"INFO booting service\n"
            b"\xff\xfe\x80 WARN invalid utf-8 bytes here\n"
            b"ERROR NullPointerException \xc3\x28 tail\n"
        )
        stdin = _BinaryTextStream(raw_input)
        stdout = _BinaryTextStream()
        stderr = io.StringIO()

        code = main(
            ["--no-audio", "--summary"],
            stdin=stdin,  # type: ignore[arg-type]
            stdout=stdout,  # type: ignore[arg-type]
            stderr=stderr,
        )

        assert code == 0
        # Byte-for-byte identical pass-through!
        assert stdout.getvalue() == raw_input
        assert "[log-sonifier]" in stderr.getvalue()
        assert "lines=3" in stderr.getvalue()
        assert "warns=1" in stderr.getvalue()
        assert "errors=1" in stderr.getvalue()

    def test_1000_lines_burst_passes_through_fast_and_complete(self) -> None:
        lines = [
            f"2026-01-01 INFO request id={i}\n"
            if i % 250 != 0
            else f"2026-01-01 ERROR timeout id={i}\n"
            for i in range(1000)
        ]
        payload = "".join(lines)
        stdin = io.StringIO(payload)
        stdout = io.StringIO()
        stderr = io.StringIO()

        t0 = time.perf_counter()
        code = main(
            ["--no-audio", "--rate-limit", "8", "--summary"],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )
        elapsed_s = time.perf_counter() - t0

        assert code == 0
        assert stdout.getvalue() == payload
        # Main pass-through loop must remain fast even under 1000 lines.
        assert elapsed_s < 1.5
        assert "lines=1000" in stderr.getvalue()

    def test_record_flag_and_mute_normal_with_custom_rules(self, tmp_path: Path) -> None:
        wav_file = tmp_path / "session.wav"
        rules_file = Path(__file__).resolve().parents[1] / "config" / "default_rules.toml"
        stdin = io.StringIO(
            "INFO normal line one\n"
            "INFO normal line two\n"
            "WARN high latency\n"
            "ERROR payment failed\n"
        )
        stdout = io.StringIO()
        stderr = io.StringIO()

        code = main(
            [
                "--no-audio",
                "--mute-normal",
                "--rules",
                str(rules_file),
                "--record",
                str(wav_file),
                "--volume",
                "0.7",
                "--summary",
            ],
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
        )

        assert code == 0
        assert "ERROR payment failed\n" in stdout.getvalue()
        assert "matched=2" in stderr.getvalue()
        assert wav_file.exists()
        with wave.open(str(wav_file), "rb") as wf:
            assert wf.getnframes() > 0

    def test_invalid_rate_limit_returns_exit_code_2(self) -> None:
        stderr = io.StringIO()
        code = main(
            ["--no-audio", "--rate-limit", "0"],
            stdin=io.StringIO("INFO hi\n"),
            stdout=io.StringIO(),
            stderr=stderr,
        )
        assert code == 2
        assert "Configuration error" in stderr.getvalue()

    def test_hud_and_no_metric_pitch_flags_keep_stdout_clean(self) -> None:
        payload = (
            "INFO GET /ok latency=12ms\n"
            "WARNING slow query duration=480ms\n"
            "ERROR boom\n"
        )
        stdout = io.StringIO()
        stderr = io.StringIO()

        code = main(
            ["--no-audio", "--hud", "--no-metric-pitch", "--summary"],
            stdin=io.StringIO(payload),
            stdout=stdout,
            stderr=stderr,
        )
        assert code == 0
        # HUD and summary must never leak into stdout!
        assert stdout.getvalue() == payload
        assert "[log-sonifier]" in stderr.getvalue()
        assert "lines=3" in stderr.getvalue()

    def test_run_subcommand_streams_child_and_preserves_exit_code(self) -> None:
        stdout = _BinaryTextStream()
        stderr = io.StringIO()
        code = main(
            [
                "--no-audio",
                "--no-auto-config",
                "--profile",
                "build",
                "--summary",
                "run",
                "--",
                sys.executable,
                "-c",
                "import sys; print('INFO build step'); print('FAILED test_x'); sys.exit(7)",
            ],
            stdout=stdout,  # type: ignore[arg-type]
            stderr=stderr,
        )

        assert code == 7
        out_text = stdout.getvalue().decode("utf-8")
        assert "INFO build step" in out_text
        assert "FAILED test_x" in out_text
        assert "errors=1" in stderr.getvalue()

    def test_test_sounds_preview_and_wav_export(self, tmp_path: Path) -> None:
        wav_file = tmp_path / "preview.wav"
        stderr = io.StringIO()
        code = main(
            [
                "--no-audio",
                "--no-auto-config",
                "--profile",
                "pentatonic",
                "--test-sounds",
                "--record",
                str(wav_file),
            ],
            stdout=io.StringIO(),
            stderr=stderr,
        )
        assert code == 0
        assert "preview: error" in stderr.getvalue()
        assert wav_file.exists()
        with wave.open(str(wav_file), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getnframes() > 0

    def test_follow_file_reads_appended_lines_and_handles_truncation(self, tmp_path: Path) -> None:
        log_file = tmp_path / "app.log"
        log_file.write_text("INFO initial line\n", encoding="utf-8")

        out = _BinaryTextStream()
        matcher = RuleMatcher(profile="ambient")
        throttler = EventThrottler(max_events_per_sec=20.0)
        player = AudioPlayer(enable_audio=False)
        player.start()
        stop_flag = False

        def _writer() -> None:
            time.sleep(0.08)
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write("WARN appended line\n")
            time.sleep(0.08)
            # Truncate file and write new line (simulates copytruncate log rotation).
            log_file.write_text("ERROR after truncate\n", encoding="utf-8")
            time.sleep(0.12)
            nonlocal stop_flag
            stop_flag = True

        t = threading.Thread(target=_writer)
        t.start()
        try:
            count = follow_file(
                log_file,
                out_stream=out,  # type: ignore[arg-type]
                matcher=matcher,
                throttler=throttler,
                player=player,
                from_start=True,
                poll_interval_s=0.02,
                stop_predicate=lambda: stop_flag,
            )
        finally:
            t.join()
            player.stop(drain=True)

        text = out.getvalue().decode("utf-8")
        assert count == 3
        assert "INFO initial line" in text
        assert "WARN appended line" in text
        assert "ERROR after truncate" in text

    def test_ignore_flag_and_list_devices_and_hotkeys(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        code = main(
            [
                "--no-audio",
                "--no-auto-config",
                "--ignore",
                "/healthz",
                "--summary",
            ],
            stdin=io.StringIO("INFO /healthz\nERROR real problem\n"),
            stdout=stdout,
            stderr=stderr,
        )
        assert code == 0
        assert "INFO /healthz\n" in stdout.getvalue()
        assert "matched=1" in stderr.getvalue()

        dev_out = io.StringIO()
        assert main(["--list-devices"], stdout=dev_out, stderr=io.StringIO()) == 0
        assert len(dev_out.getvalue()) > 0

        events: list[str] = []
        assert (
            handle_hotkey(
                "m",
                toggle_mute=lambda: (events.append("m") or True),
                adjust_volume=lambda d: (events.append(f"v{d}") or 0.5),
                toggle_normal=lambda: (events.append("n") or True),
                play_test=lambda: events.append("t"),
            )
            == "mute"
        )
        assert (
            handle_hotkey(
                "+",
                toggle_mute=lambda: False,
                adjust_volume=lambda d: (events.append(f"v{d}") or 0.6),
                toggle_normal=lambda: False,
                play_test=lambda: None,
            )
            == "volume_up"
        )
        assert (
            handle_hotkey(
                "-",
                toggle_mute=lambda: False,
                adjust_volume=lambda d: (events.append(f"v{d}") or 0.4),
                toggle_normal=lambda: False,
                play_test=lambda: None,
            )
            == "volume_down"
        )
        assert (
            handle_hotkey(
                "n",
                toggle_mute=lambda: False,
                adjust_volume=lambda d: 0.5,
                toggle_normal=lambda: (events.append("n") or True),
                play_test=lambda: None,
            )
            == "toggle_normal"
        )
        assert (
            handle_hotkey(
                "t",
                toggle_mute=lambda: False,
                adjust_volume=lambda d: 0.5,
                toggle_normal=lambda: False,
                play_test=lambda: events.append("t"),
            )
            == "test"
        )
        assert events == ["m", "v0.1", "v-0.1", "n", "t"]
