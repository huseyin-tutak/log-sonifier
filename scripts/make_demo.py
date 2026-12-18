"""Generate a deterministic showcase WAV recording (and optional MP4 mux via ffmpeg).

Example:
    python scripts/make_demo.py --duration 12 --out demo.wav
    python scripts/make_demo.py --duration 12 --out demo.wav --video terminal.mp4 --mp4 showcase.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a deterministic log-sonifier demo.")
    parser.add_argument("--duration", type=float, default=12.0, help="Duration in seconds.")
    parser.add_argument("--profile", default="pentatonic", help="Acoustic profile.")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed.")
    parser.add_argument("--out", type=Path, default=Path("demo.wav"), help="Output WAV path.")
    parser.add_argument("--video", type=Path, default=None, help="Optional screen capture MP4.")
    parser.add_argument("--mp4", type=Path, default=None, help="Output muxed MP4 path.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    fake_logs = repo_root / "scripts" / "fake_logs.py"

    cmd = [
        sys.executable,
        "-m",
        "log_sonifier",
        "--profile",
        args.profile,
        "--no-audio",
        "--record",
        str(args.out),
        "--summary",
        "run",
        "--",
        sys.executable,
        "-u",
        str(fake_logs),
        "--duration",
        str(args.duration),
        "--seed",
        str(args.seed),
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        return res.returncode

    if args.video is not None and args.mp4 is not None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            sys.stderr.write("ffmpeg not found on PATH; skipping MP4 mux.\n")
            return 1
        mux_cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(args.video),
            "-i",
            str(args.out),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(args.mp4),
        ]
        return subprocess.run(mux_cmd, check=False).returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
