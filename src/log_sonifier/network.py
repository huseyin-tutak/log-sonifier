"""UDP and TCP network log listener (Syslog / newline-delimited streams)."""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable


def parse_listen_spec(spec: str) -> tuple[str, str, int]:
    """Parse ``udp:PORT``, ``udp:HOST:PORT``, ``tcp:PORT``, or ``tcp:HOST:PORT``.

    Defaults to ``127.0.0.1`` when host is omitted.
    """
    parts = spec.strip().split(":")
    if len(parts) not in (2, 3):
        raise ValueError(
            f"Invalid --listen spec {spec!r}. Expected 'udp:PORT', 'tcp:PORT', "
            "'udp:HOST:PORT', or 'tcp:HOST:PORT'."
        )
    proto = parts[0].lower()
    if proto not in ("udp", "tcp"):
        raise ValueError(f"Unsupported protocol {proto!r}. Expected 'udp' or 'tcp'.")

    if len(parts) == 2:
        host = "127.0.0.1"
        port_str = parts[1]
    else:
        host = parts[1] or "127.0.0.1"
        port_str = parts[2]

    try:
        port = int(port_str)
    except ValueError as exc:
        raise ValueError(f"Invalid port {port_str!r} in --listen spec {spec!r}") from exc
    if not (0 <= port <= 65535):
        raise ValueError(f"Port must be in [0, 65535], got {port}")

    return proto, host, port


class NetworkListener:
    """Listens on a UDP or TCP socket and delivers raw log lines to a callback."""

    def __init__(
        self,
        spec: str,
        on_line: Callable[[bytes], None],
        *,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.proto, self.host, self.requested_port = parse_listen_spec(spec)
        self._on_line = on_line
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._sock: socket.socket | None = None
        self.bound_port: int = self.requested_port
        self._ready_event = threading.Event()

    def wait_ready(self, timeout: float = 2.0) -> bool:
        """Wait until the listening socket is bound and accepting traffic."""
        return self._ready_event.wait(timeout=timeout)

    def stop(self) -> None:
        """Signal the listener loop to shut down cleanly."""
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass

    def serve_forever(self) -> None:
        """Bind the socket and dispatch incoming lines until stopped or interrupted."""
        if self.proto == "udp":
            self._serve_udp()
        else:
            self._serve_tcp()

    def _serve_udp(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.requested_port))
        sock.settimeout(0.1)
        self._sock = sock
        self.bound_port = int(sock.getsockname()[1])
        self._ready_event.set()

        try:
            while not self._stop_event.is_set():
                try:
                    data, _addr = sock.recvfrom(65535)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not data:
                    continue
                for line in data.splitlines(keepends=True):
                    if not line.endswith(b"\n"):
                        line += b"\n"
                    self._on_line(line)
        finally:
            try:
                sock.close()
            except OSError:
                pass
            self._sock = None

    def _handle_tcp_client(self, conn: socket.socket) -> None:
        conn.settimeout(0.2)
        buf = b""
        try:
            while not self._stop_event.is_set():
                try:
                    chunk = conn.recv(8192)
                except TimeoutError:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self._on_line(line + b"\n")
            if buf:
                self._on_line(buf + b"\n")
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _serve_tcp(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.requested_port))
        sock.listen(16)
        sock.settimeout(0.1)
        self._sock = sock
        self.bound_port = int(sock.getsockname()[1])
        self._ready_event.set()

        client_threads: list[threading.Thread] = []
        try:
            while not self._stop_event.is_set():
                try:
                    conn, _addr = sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                t = threading.Thread(
                    target=self._handle_tcp_client,
                    args=(conn,),
                    daemon=True,
                )
                t.start()
                client_threads.append(t)
        finally:
            try:
                sock.close()
            except OSError:
                pass
            self._sock = None
            for t in client_threads:
                t.join(timeout=0.3)
