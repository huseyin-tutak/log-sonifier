"""Interactive configuration wizard for generating ``log-sonifier.toml``."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from log_sonifier.rules import VALID_PROFILES, default_rules


def render_toml_config(
    *,
    profile: str = "pentatonic",
    ignore_patterns: Sequence[str] = (),
    mute_normal: bool = False,
) -> str:
    """Serialize a clean, commented ``log-sonifier.toml`` from a built-in profile."""
    rules = default_rules(profile)
    lines: list[str] = [
        f"# log-sonifier configuration generated from the '{profile}' profile.",
        "# Auto-discovered from ./log-sonifier.toml or passed via --rules.",
        "",
    ]

    for idx, pat in enumerate(ignore_patterns, start=1):
        escaped = pat.replace("'", "''")
        lines.extend(
            [
                "[[rules]]",
                f'name = "ignore_{idx}"',
                f"pattern = '{escaped}'",
                "ignore = true",
                "",
            ]
        )

    for rule in rules:
        if mute_normal and rule.kind == "normal":
            continue
        escaped_pat = rule.pattern.pattern.replace("'", "''")
        lines.extend(
            [
                "[[rules]]",
                f'name = "{rule.name}"',
                f"pattern = '{escaped_pat}'",
                f'kind = "{rule.kind}"',
                f"pitch_hz = {rule.pitch_hz}",
            ]
        )
        if rule.chord_pitches_hz:
            chords = ", ".join(str(f) for f in rule.chord_pitches_hz)
            lines.append(f"chord_pitches_hz = [{chords}]")
        lines.extend(
            [
                f"duration_ms = {rule.duration_ms}",
                f"gain = {rule.gain}",
                f'waveform = "{rule.waveform}"',
                f"priority = {rule.priority}",
                f"pan = {rule.pan}",
            ]
        )
        if rule.arpeggio_step_ms > 0:
            lines.append(f"arpeggio_step_ms = {rule.arpeggio_step_ms}")
        lines.append("case_sensitive = false")

        if rule.metric_mapping is not None:
            mm = rule.metric_mapping
            escaped_metric = mm.pattern.pattern.replace("'", "''")
            lines.extend(
                [
                    "",
                    "[rules.metric]",
                    f"pattern = '{escaped_metric}'",
                    f"min_value = {mm.min_value}",
                    f"max_value = {mm.max_value}",
                    f"min_pitch_hz = {mm.min_pitch_hz}",
                    f"max_pitch_hz = {mm.max_pitch_hz}",
                    f'scale = "{mm.scale}"',
                ]
            )
        lines.append("")

    return "\n".join(lines)


def _prompt(
    question: str,
    default: str,
    in_stream: TextIO,
    out_stream: TextIO,
) -> str:
    out_stream.write(f"{question} [{default}]: ")
    out_stream.flush()
    raw = in_stream.readline()
    if not raw:
        return default
    answer = raw.strip()
    return answer if answer else default


def run_init_wizard(
    *,
    output_path: Path = Path("log-sonifier.toml"),
    profile: str = "pentatonic",
    ignore_patterns: Sequence[str] = (),
    mute_normal: bool = False,
    non_interactive: bool = False,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
) -> Path:
    """Create a ``log-sonifier.toml`` interactively (or directly with ``non_interactive=True``)."""
    inp = in_stream if in_stream is not None else sys.stdin
    out = out_stream if out_stream is not None else sys.stdout

    chosen_profile = profile
    chosen_mute = mute_normal
    chosen_ignores = list(ignore_patterns)

    if not non_interactive:
        out.write("log-sonifier configuration wizard\n")
        profiles_hint = "/".join(VALID_PROFILES)
        ans_profile = _prompt(
            f"Choose base profile ({profiles_hint})",
            profile,
            inp,
            out,
        ).lower()
        if ans_profile in VALID_PROFILES:
            chosen_profile = ans_profile

        ans_mute = _prompt(
            "Silence normal log line clicks? (y/N)",
            "y" if mute_normal else "n",
            inp,
            out,
        ).lower()
        chosen_mute = ans_mute in ("y", "yes", "1", "true")

        ans_ignore = _prompt(
            "Comma-separated regex patterns to ignore (e.g. /healthz,kube-probe)",
            ",".join(ignore_patterns),
            inp,
            out,
        )
        chosen_ignores = [p.strip() for p in ans_ignore.split(",") if p.strip()]

    content = render_toml_config(
        profile=chosen_profile,
        ignore_patterns=chosen_ignores,
        mute_normal=chosen_mute,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    out.write(f"Wrote {output_path} (profile={chosen_profile})\n")
    out.flush()
    return output_path
