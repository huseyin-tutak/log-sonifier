"""Generate a reproducible animated terminal & waveform showcase SVG from real synth DSP."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from log_sonifier.synth import ADSR, synthesize_arpeggio, synthesize_chord, synthesize_tone


def _samples_to_svg_path(
    samples: np.ndarray,
    *,
    x0: float,
    y_center: float,
    width: float,
    amp_px: float,
    points: int = 120,
) -> str:
    if samples.size == 0:
        return f"M {x0:.1f} {y_center:.1f} L {x0 + width:.1f} {y_center:.1f}"
    idx = np.linspace(0, samples.size - 1, points).astype(int)
    picked = samples[idx]
    peak = float(np.max(np.abs(picked))) or 1.0
    norm = picked / peak
    coords: list[str] = []
    for i, val in enumerate(norm):
        x = x0 + (i / max(1, points - 1)) * width
        y = y_center - float(val) * amp_px
        prefix = "M" if i == 0 else "L"
        coords.append(f"{prefix} {x:.1f} {y:.1f}")
    return " ".join(coords)


def render_demo_svg() -> str:
    """Synthesize real ADSR clips and render an animated terminal + oscilloscope SVG."""
    sr = 22050
    w_normal = synthesize_tone(
        523.25,
        duration_ms=42.0,
        gain=0.8,
        waveform="sine",
        sample_rate=sr,
        adsr=ADSR(attack_ms=4.0, decay_ms=10.0, sustain_level=0.5, release_ms=18.0),
    )
    w_warn = synthesize_chord(
        (293.66, 349.23),
        duration_ms=130.0,
        gain=0.8,
        waveform="triangle",
        sample_rate=sr,
    )
    w_error = synthesize_chord(
        (220.0, 261.63, 329.63),
        duration_ms=220.0,
        gain=0.85,
        waveform="triangle",
        sample_rate=sr,
    )
    w_anom = synthesize_arpeggio(
        (659.25, 783.99, 987.77),
        note_duration_ms=150.0,
        step_ms=35.0,
        gain=0.8,
        waveform="sine",
        sample_rate=sr,
    )

    p_normal = _samples_to_svg_path(w_normal, x0=36, y_center=335, width=185, amp_px=26)
    p_warn = _samples_to_svg_path(w_warn, x0=242, y_center=335, width=185, amp_px=28)
    p_error = _samples_to_svg_path(w_error, x0=448, y_center=335, width=185, amp_px=30)
    p_anom = _samples_to_svg_path(w_anom, x0=654, y_center=335, width=185, amp_px=28)

    return f"""<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 880 415" width="880" height="415">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a0f18"/>
      <stop offset="100%" stop-color="#111827"/>
    </linearGradient>
    <style>
      .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
      .title {{ font-size: 13px; fill: #94a3b8; }}
      .cmd {{ font-size: 12.5px; fill: #38bdf8; }}
      .log {{ font-size: 12px; fill: #e2e8f0; }}
      .warn {{ font-size: 12px; fill: #facc15; }}
      .err {{ font-size: 12px; fill: #f87171; font-weight: 600; }}
      .anom {{ font-size: 12px; fill: #c084fc; font-weight: 600; }}
      .dim {{ font-size: 11px; fill: #64748b; }}
      .hud {{ font-size: 11.5px; fill: #cbd5e1; }}
      .lbl {{ font-size: 11px; font-weight: 600; }}
      .pulse {{ animation: glow 3.2s ease-in-out infinite; }}
      .pulse2 {{ animation: glow 3.2s ease-in-out 0.8s infinite; }}
      .pulse3 {{ animation: glow 3.2s ease-in-out 1.6s infinite; }}
      .pulse4 {{ animation: glow 3.2s ease-in-out 2.4s infinite; }}
      @keyframes glow {{
        0%, 100% {{ opacity: 0.55; }}
        50% {{ opacity: 1.0; }}
      }}
    </style>
  </defs>

  <!-- Outer window -->
  <rect x="2" y="2" width="876" height="411" rx="12"
        fill="url(#bg)" stroke="#1f2937" stroke-width="2"/>
  <rect x="2" y="2" width="876" height="34" rx="12" fill="#0f172a"/>
  <rect x="2" y="24" width="876" height="12" fill="#0f172a"/>
  <circle cx="22" cy="19" r="5.5" fill="#ef4444"/>
  <circle cx="40" cy="19" r="5.5" fill="#f59e0b"/>
  <circle cx="58" cy="19" r="5.5" fill="#22c55e"/>
  <text x="440" y="23" text-anchor="middle" class="mono title">
    log-sonifier --profile pentatonic --drone --tui run -- api-server
  </text>

  <!-- Terminal stream panel -->
  <rect x="22" y="48" width="836" height="214" rx="8" fill="#060a10" stroke="#1e293b"/>
  <text x="36" y="70" class="mono cmd">
    $ log-sonifier --profile pentatonic --drone --hud --highlight run -- ./server
  </text>
  <text x="36" y="94" class="mono log">
    12:52:01.104Z INFO  GET /api/v1/health 200 OK latency=4ms
  </text>
  <text x="690" y="94" class="mono dim">[523Hz  pan  0.00]</text>
  <text x="36" y="114" class="mono log">
    12:52:01.271Z INFO  POST /api/v1/search 200 OK latency=240ms
  </text>
  <text x="690" y="114" class="mono dim">[659Hz  pan -0.20]</text>
  <text x="36" y="134" class="mono warn">
    12:52:01.438Z WARN  slow query detected duration=480ms table=events
  </text>
  <text x="690" y="134" class="mono warn">[392Hz  pan +0.25]</text>
  <text x="36" y="154" class="mono err">
    12:52:01.605Z ERROR database connection refused host=pg-primary:5432
  </text>
  <text x="690" y="154" class="mono err">[147Hz  DUCK + A-m9]</text>
  <text x="36" y="174" class="mono anom">
    12:52:01.772Z INFO  GET /api/v1/export 200 OK latency=1840ms  (z=4.2)
  </text>
  <text x="690" y="174" class="mono anom">[ARP  659-&gt;988Hz]</text>
  <text x="36" y="194" class="mono log">
    12:52:01.940Z INFO  worker-3 processed job_id=94821 in 12ms
  </text>
  <text x="690" y="194" class="mono dim">[523Hz  pan +0.15]</text>

  <!-- Live HUD Bar -->
  <rect x="34" y="216" width="812" height="32" rx="5" fill="#0f172a" stroke="#1e293b"/>
  <rect x="42" y="222" width="102" height="20" rx="4" fill="#38bdf8"/>
  <text x="93" y="236" text-anchor="middle" class="mono"
        font-size="11.5" font-weight="700" fill="#020617">log-sonifier</text>
  <text x="154" y="236" class="mono hud">
    [pentatonic|LIVE+DRONE] ▁▂▃▆█▄▂▁  lines:1,240  rate:420/min  warn:14  err:3 (0.2%)
  </text>

  <!-- Procedural DSP Waveform Strip -->
  <text x="24" y="282" class="mono dim">
    PROCEDURAL NUMPY ADSR WAVEFORMS (ZERO EXTERNAL AUDIO FILES)
  </text>

  <rect x="24" y="292" width="208" height="104" rx="8" fill="#060a10" stroke="#1e293b"/>
  <text x="36" y="308" class="mono lbl" fill="#38bdf8">NORMAL // 523Hz Sine</text>
  <path d="{p_normal}" fill="none" stroke="#38bdf8" stroke-width="2" class="pulse"/>
  <text x="36" y="384" class="mono dim">42ms droplet · pentatonic</text>

  <rect x="230" y="292" width="208" height="104" rx="8" fill="#060a10" stroke="#1e293b"/>
  <text x="242" y="308" class="mono lbl" fill="#facc15">WARN // Minor Interval</text>
  <path d="{p_warn}" fill="none" stroke="#facc15" stroke-width="2" class="pulse2"/>
  <text x="242" y="384" class="mono dim">130ms · pan +0.25 right</text>

  <rect x="436" y="292" width="208" height="104" rx="8" fill="#060a10" stroke="#1e293b"/>
  <text x="448" y="308" class="mono lbl" fill="#f87171">ERROR // Warm Triad</text>
  <path d="{p_error}" fill="none" stroke="#f87171" stroke-width="2" class="pulse3"/>
  <text x="448" y="384" class="mono dim">260ms · sidechain ducking</text>

  <rect x="642" y="292" width="214" height="104" rx="8" fill="#060a10" stroke="#1e293b"/>
  <text x="654" y="308" class="mono lbl" fill="#c084fc">ANOMALY // Z-Score Arp</text>
  <path d="{p_anom}" fill="none" stroke="#c084fc" stroke-width="2" class="pulse4"/>
  <text x="654" y="384" class="mono dim">E5 -&gt; G5 -&gt; B5 shimmer</text>
</svg>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Render docs/assets/demo.svg from real synth DSP.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/assets/demo.svg"),
        help="Destination SVG file path.",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_demo_svg(), encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
