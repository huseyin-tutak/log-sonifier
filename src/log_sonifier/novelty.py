"""Zero-config streaming log template learner and novelty detector (Drain-inspired)."""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from log_sonifier.rules import PRIORITY_WARN, SoundEvent

_ISO_TS_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d{1,6})?(?:Z|[+-]\d{2}:?\d{2})?"
)
_CLF_TS_RE = re.compile(r"\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}(?:\s*[+-]\d{4})?")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE)
_KV_VAL_RE = re.compile(r"(\b[a-zA-Z_][\w.-]*=)(?:'[^']*'|\"[^\"]*\"|\S+)")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?:ms|us|ns|s|kb|mb|gb|%)?\b", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def extract_log_template(line: str, *, max_len: int = 120) -> str:
    """Mask variable tokens in ``line`` to produce a stable structural log template."""
    text = line.lstrip("\ufeff").strip()
    if not text:
        return ""
    text = _ISO_TS_RE.sub("<TS>", text)
    text = _CLF_TS_RE.sub("<TS>", text)
    text = _UUID_RE.sub("<UUID>", text)
    text = _IP_RE.sub("<IP>", text)
    text = _HEX_RE.sub("<HEX>", text)
    text = _KV_VAL_RE.sub(r"\1<*>", text)
    text = _NUM_RE.sub("<N>", text)
    text = _WS_RE.sub(" ", text).strip()
    return text[:max_len]


@dataclass(frozen=True, slots=True)
class NoveltyHit:
    """Represents a newly discovered structural log template seen after baseline warm-up."""

    template: str
    unique_templates: int
    lines_seen: int


class NoveltyDetector:
    """Learns recurring log templates in O(1) per line and chimes on never-before-seen patterns.

    During the initial ``warmup_lines`` window, templates are learned silently to establish a
    baseline vocabulary. Afterward, any brand-new template emits a :class:`NoveltyHit`
    (rate-limited by ``min_interval_s`` so log format migrations never cause acoustic clutter).
    """

    def __init__(
        self,
        *,
        warmup_lines: int = 20,
        max_templates: int = 4096,
        min_interval_s: float = 1.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if warmup_lines < 0:
            raise ValueError(f"warmup_lines must be non-negative, got {warmup_lines}")
        if max_templates <= 0:
            raise ValueError(f"max_templates must be positive, got {max_templates}")
        if min_interval_s < 0:
            raise ValueError(f"min_interval_s must be non-negative, got {min_interval_s}")

        self.warmup_lines = int(warmup_lines)
        self.max_templates = int(max_templates)
        self.min_interval_s = float(min_interval_s)
        self._clock = clock

        self._templates: Counter[str] = Counter()
        self._lines_seen: int = 0
        self._last_emit_at: float | None = None
        self.novelties_detected: int = 0

    @property
    def unique_templates(self) -> int:
        return len(self._templates)

    def top_templates(self, limit: int = 5) -> list[tuple[str, int]]:
        """Return the most common learned log templates and their occurrence counts."""
        return self._templates.most_common(limit)

    def observe_line(self, line: str) -> NoveltyHit | None:
        """Observe a log line and return a :class:`NoveltyHit` if a novel template is discovered."""
        template = extract_log_template(line)
        if not template:
            return None

        self._lines_seen += 1
        already_known = template in self._templates
        if already_known:
            self._templates[template] += 1
            return None

        if len(self._templates) >= self.max_templates:
            # Evict least-frequent template to keep memory strictly bounded.
            rarest_key = min(self._templates, key=self._templates.__getitem__)
            del self._templates[rarest_key]
        self._templates[template] = 1

        if self._lines_seen <= self.warmup_lines:
            return None

        now = self._clock()
        if self._last_emit_at is not None and (now - self._last_emit_at) < self.min_interval_s:
            return None

        self._last_emit_at = now
        self.novelties_detected += 1
        return NoveltyHit(
            template=template,
            unique_templates=len(self._templates),
            lines_seen=self._lines_seen,
        )

    @staticmethod
    def build_event(
        hit: NoveltyHit,
        *,
        pan: float = 0.0,
        service: str | None = None,
    ) -> SoundEvent:
        """Build a crystalline two-note sparkle cue announcing a newly discovered log pattern."""
        _ = hit
        return SoundEvent(
            kind="novelty",
            pitch_hz=783.99,  # G5 -> C6 bright open fourth sparkle
            chord_pitches_hz=(1046.5,),
            duration_ms=135.0,
            gain=0.24,
            waveform="sine",
            priority=PRIORITY_WARN,
            pan=pan,
            arpeggio_step_ms=40.0,
            service=service,
        )
