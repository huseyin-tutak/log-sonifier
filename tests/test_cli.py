"""End-to-end tests for CLI pass-through, edge cases, and flags."""

from __future__ import annotations

import io
import time
import wave
from pathlib import Path

from log_sonifier.cli import main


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
