"""Shell tab-completion script generators for Bash, Zsh, Fish, and PowerShell."""

from __future__ import annotations

from log_sonifier.rules import VALID_PROFILES
from log_sonifier.synth import VALID_SCALES

SUPPORTED_SHELLS: tuple[str, ...] = ("bash", "zsh", "fish", "powershell")

_CLI_FLAGS: tuple[str, ...] = (
    "--profile",
    "--rules",
    "--no-auto-config",
    "--hot-reload",
    "--ignore",
    "--no-structured",
    "--volume",
    "--rate-limit",
    "--scale",
    "--timbre",
    "--recovery-quiet",
    "--reverb",
    "--drone",
    "--no-ducking",
    "--mono",
    "--device",
    "--list-devices",
    "--mute-normal",
    "--no-tempo-boost",
    "--no-metric-pitch",
    "--anomaly-z",
    "--no-anomaly",
    "--novelty",
    "--novelty-warmup",
    "--idle-alert",
    "--heartbeat",
    "--follow",
    "--from-start",
    "--prefix-source",
    "--replay",
    "--speed",
    "--no-coalesce-traces",
    "--listen",
    "--otlp",
    "--web",
    "--osc",
    "--webhook",
    "--notify",
    "--report",
    "--explain",
    "--no-exit-chime",
    "--test-sounds",
    "--record",
    "--no-audio",
    "--sample-rate",
    "--hud",
    "--tui",
    "--hold",
    "--highlight",
    "--keys",
    "--summary",
    "--completions",
    "--version",
    "--help",
    "run",
    "demo",
    "docker",
    "k8s",
    "init",
    "check",
)


def generate_completions(shell: str) -> str:
    """Return a ready-to-eval shell completion script for ``shell``."""
    sh = shell.strip().lower()
    flags = " ".join(_CLI_FLAGS)
    profiles = " ".join(VALID_PROFILES)
    scales = " ".join(sorted(VALID_SCALES))

    if sh == "bash":
        return (
            "_log_sonifier_complete() {\n"
            '  local cur="${COMP_WORDS[COMP_CWORD]}"\n'
            '  local prev="${COMP_WORDS[COMP_CWORD-1]}"\n'
            '  if [[ "$prev" == "--profile" ]]; then\n'
            f'    COMPREPLY=( $(compgen -W "{profiles}" -- "$cur") ); return 0\n'
            "  fi\n"
            '  if [[ "$prev" == "--scale" ]]; then\n'
            f'    COMPREPLY=( $(compgen -W "{scales}" -- "$cur") ); return 0\n'
            "  fi\n"
            f'  COMPREPLY=( $(compgen -W "{flags}" -- "$cur") )\n'
            "}\n"
            "complete -F _log_sonifier_complete log-sonifier\n"
        )

    if sh == "zsh":
        return (
            "#compdef log-sonifier\n"
            "_log_sonifier() {\n"
            "  local -a opts\n"
            f"  opts=({flags})\n"
            '  if [[ "${words[CURRENT-1]}" == "--profile" ]]; then\n'
            f"    compadd {profiles}; return\n"
            "  fi\n"
            '  if [[ "${words[CURRENT-1]}" == "--scale" ]]; then\n'
            f"    compadd {scales}; return\n"
            "  fi\n"
            "  compadd -- $opts\n"
            "}\n"
            "compdef _log_sonifier log-sonifier\n"
        )

    if sh == "fish":
        lines = [
            f"complete -c log-sonifier -l profile -xa '{profiles}'",
            f"complete -c log-sonifier -l scale -xa '{scales}'",
            "complete -c log-sonifier -n '__fish_use_subcommand' -a 'run' -d 'Wrap a command'",
            "complete -c log-sonifier -n '__fish_use_subcommand' -a 'init' -d 'Create config'",
            "complete -c log-sonifier -n '__fish_use_subcommand' -a 'check' -d 'Validate TOML'",
        ]
        for flag in _CLI_FLAGS:
            if flag.startswith("--") and flag not in ("--profile", "--scale"):
                lines.append(f"complete -c log-sonifier -l {flag[2:]}")
        return "\n".join(lines) + "\n"

    if sh == "powershell":
        flag_list = ", ".join(f"'{f}'" for f in _CLI_FLAGS)
        prof_list = ", ".join(f"'{p}'" for p in VALID_PROFILES)
        scale_list = ", ".join(f"'{s}'" for s in sorted(VALID_SCALES))
        return (
            "Register-ArgumentCompleter -Native -CommandName log-sonifier -ScriptBlock {\n"
            "  param($wordToComplete, $commandAst, $cursorPosition)\n"
            f"  $flags = @({flag_list})\n"
            f"  $profiles = @({prof_list})\n"
            f"  $scales = @({scale_list})\n"
            "  $tokens = $commandAst.CommandElements | ForEach-Object { $_.Extent.Text }\n"
            "  $prev = if ($tokens.Count -ge 2) { $tokens[$tokens.Count - 2] } else { '' }\n"
            "  $pool = if ($prev -eq '--profile') { $profiles } "
            "elseif ($prev -eq '--scale') { $scales } else { $flags }\n"
            "  $pool | Where-Object { $_ -like \"$wordToComplete*\" } | ForEach-Object {\n"
            "    [System.Management.Automation.CompletionResult]::new("
            "$_, $_, 'ParameterValue', $_)\n"
            "  }\n"
            "}\n"
        )

    raise ValueError(
        f"Unsupported shell {shell!r}. Supported shells: {', '.join(SUPPORTED_SHELLS)}."
    )
