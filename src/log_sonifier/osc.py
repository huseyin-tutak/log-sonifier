"""Zero-dependency Open Sound Control (OSC 1.0) UDP sender for DAWs and live-coding synths."""

from __future__ import annotations

import socket
import struct
from typing import TypeAlias

from log_sonifier.rules import SoundEvent

OscArg: TypeAlias = int | float | str


def _pad_osc_bytes(raw: bytes) -> bytes:
    """Append at least one null byte and pad to a 4-byte boundary per OSC 1.0."""
    padded = raw + b"\x00"
    rem = len(padded) % 4
    if rem:
        padded += b"\x00" * (4 - rem)
    return padded


def encode_osc_message(address: str, *args: OscArg) -> bytes:
    """Encode an OSC 1.0 binary message packet supporting ``int``, ``float``, and ``str`` args."""
    if not address.startswith("/"):
        raise ValueError(f"OSC address must start with '/', got {address!r}")

    type_tags = [","]
    payload_parts: list[bytes] = []

    for arg in args:
        if isinstance(arg, bool):
            type_tags.append("i")
            payload_parts.append(struct.pack(">i", 1 if arg else 0))
        elif isinstance(arg, int):
            type_tags.append("i")
            payload_parts.append(struct.pack(">i", arg))
        elif isinstance(arg, float):
            type_tags.append("f")
            payload_parts.append(struct.pack(">f", arg))
        elif isinstance(arg, str):
            type_tags.append("s")
            payload_parts.append(_pad_osc_bytes(arg.encode("utf-8")))
        else:
            raise TypeError(f"Unsupported OSC argument type: {type(arg).__name__}")

    header = _pad_osc_bytes(address.encode("utf-8"))
    tags = _pad_osc_bytes("".join(type_tags).encode("ascii"))
    return header + tags + b"".join(payload_parts)


def parse_osc_spec(spec: str) -> tuple[str, int]:
    """Parse ``PORT`` or ``HOST:PORT`` for ``--osc`` (defaults host to ``127.0.0.1``)."""
    stripped = spec.strip()
    if ":" in stripped:
        host, port_str = stripped.rsplit(":", 1)
        host = host or "127.0.0.1"
    else:
        host = "127.0.0.1"
        port_str = stripped
    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"Invalid --osc port {port_str!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"OSC port must be in [1, 65535], got {port}")
    return host, port


class OSCSender:
    """Non-blocking UDP OSC 1.0 broadcaster for Sonic Pi, SuperCollider, VCV Rack, and DAWs."""

    def __init__(self, spec: str = "127.0.0.1:9000") -> None:
        self.host, self.port = parse_osc_spec(spec)
        self._sock: socket.socket | None = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self.sent_messages: int = 0
        self.send_errors: int = 0

    def send(self, address: str, *args: OscArg) -> bool:
        """Encode and fire a single OSC UDP datagram without blocking."""
        sock = self._sock
        if sock is None:
            return False
        packet = encode_osc_message(address, *args)
        try:
            sock.sendto(packet, (self.host, self.port))
            self.sent_messages += 1
            return True
        except OSError:
            self.send_errors += 1
            return False

    def send_event(self, event: SoundEvent) -> bool:
        """Broadcast a synthesized sound event to ``/log_sonifier/event``."""
        return self.send(
            "/log_sonifier/event",
            event.kind,
            float(event.pitch_hz),
            float(event.duration_ms),
            float(event.gain),
            float(event.pan),
            int(event.priority),
        )

    def send_error_rate(self, rate: float) -> bool:
        """Broadcast live error ratio (``0.0..1.0``) to ``/log_sonifier/error_rate``."""
        return self.send("/log_sonifier/error_rate", float(rate))

    def send_latency(self, latency_ms: float) -> bool:
        """Broadcast captured latency metric in ms to ``/log_sonifier/latency``."""
        return self.send("/log_sonifier/latency", float(latency_ms))

    def close(self) -> None:
        """Close the underlying UDP socket."""
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
