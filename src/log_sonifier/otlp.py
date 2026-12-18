"""Zero-dependency OpenTelemetry OTLP/HTTP JSON log receiver (POST /v1/logs)."""

from __future__ import annotations

import gzip
import json
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

_LATENCY_ATTR_KEYS: tuple[str, ...] = (
    "latency_ms",
    "duration_ms",
    "elapsed_ms",
    "http.server.duration",
    "http.client.duration",
    "db.duration_ms",
)


def parse_otlp_spec(spec: str) -> tuple[str, int]:
    """Parse ``PORT`` or ``HOST:PORT`` for ``--otlp`` (defaults host to ``127.0.0.1``)."""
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
        raise ValueError(f"Invalid --otlp port {port_str!r}") from exc
    if not (0 <= port <= 65535):
        raise ValueError(f"OTLP port must be in [0, 65535], got {port}")
    return host, port


def _extract_any_value(raw: object) -> object:
    """Unwrap an OTLP ``AnyValue`` JSON object into a plain Python scalar or dict."""
    if not isinstance(raw, dict):
        return raw
    if "stringValue" in raw:
        return str(raw["stringValue"])
    if "intValue" in raw:
        try:
            return int(raw["intValue"])
        except (TypeError, ValueError):
            return str(raw["intValue"])
    if "doubleValue" in raw:
        try:
            return float(raw["doubleValue"])
        except (TypeError, ValueError):
            return str(raw["doubleValue"])
    if "boolValue" in raw:
        return bool(raw["boolValue"])
    if "kvlistValue" in raw and isinstance(raw["kvlistValue"], dict):
        values = raw["kvlistValue"].get("values")
        if isinstance(values, list):
            return _extract_attributes(values)
    if "arrayValue" in raw and isinstance(raw["arrayValue"], dict):
        values = raw["arrayValue"].get("values")
        if isinstance(values, list):
            return [_extract_any_value(v) for v in values]
    return raw


def _extract_attributes(raw_attrs: object) -> dict[str, object]:
    out: dict[str, object] = {}
    if not isinstance(raw_attrs, list):
        return out
    for item in raw_attrs:
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        if isinstance(key, str) and "value" in item:
            out[key] = _extract_any_value(item["value"])
    return out


def _severity_from_record(rec: dict[str, Any]) -> str:
    sev_text = rec.get("severityText")
    if isinstance(sev_text, str) and sev_text.strip():
        return sev_text.strip().upper()
    sev_num = rec.get("severityNumber")
    if isinstance(sev_num, int) and not isinstance(sev_num, bool):
        if sev_num >= 21:
            return "FATAL"
        if sev_num >= 17:
            return "ERROR"
        if sev_num >= 13:
            return "WARN"
        if sev_num >= 9:
            return "INFO"
        if sev_num >= 1:
            return "DEBUG"
    return "INFO"


def parse_otlp_logs_payload(payload: dict[str, Any]) -> list[str]:
    """Convert an OTLP/HTTP JSON ``ExportLogsServiceRequest`` into structured JSON log lines."""
    resource_logs = payload.get("resourceLogs")
    if not isinstance(resource_logs, list):
        return []

    lines: list[str] = []
    for res_entry in resource_logs:
        if not isinstance(res_entry, dict):
            continue
        res_obj = res_entry.get("resource")
        res_attrs = (
            _extract_attributes(res_obj.get("attributes"))
            if isinstance(res_obj, dict)
            else {}
        )
        service_name = str(res_attrs.get("service.name", "")).strip() or "otel-service"

        scope_logs = res_entry.get("scopeLogs")
        if not isinstance(scope_logs, list):
            continue

        for scope_entry in scope_logs:
            if not isinstance(scope_entry, dict):
                continue
            records = scope_entry.get("logRecords")
            if not isinstance(records, list):
                continue

            for rec in records:
                if not isinstance(rec, dict):
                    continue
                rec_attrs = _extract_attributes(rec.get("attributes"))
                level = _severity_from_record(rec)
                body_val = _extract_any_value(rec.get("body", ""))
                message = (
                    body_val
                    if isinstance(body_val, str)
                    else json.dumps(body_val, ensure_ascii=False)
                )

                entry: dict[str, object] = {
                    "service": str(rec_attrs.get("service.name", service_name)),
                    "level": level,
                    "message": message,
                }
                for key in _LATENCY_ATTR_KEYS:
                    val = rec_attrs.get(key)
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        entry["latency_ms"] = float(val)
                        break

                status_raw = rec_attrs.get("http.response.status_code") or rec_attrs.get(
                    "http.status_code"
                )
                if isinstance(status_raw, int) and not isinstance(status_raw, bool):
                    entry["status"] = status_raw

                lines.append(json.dumps(entry, ensure_ascii=False) + "\n")

    return lines


class OTLPReceiver:
    """Zero-dependency HTTP/JSON OpenTelemetry ``/v1/logs`` receiver (gzip supported)."""

    def __init__(
        self,
        spec: str = "127.0.0.1:4318",
        on_line: Callable[[bytes], None] | None = None,
    ) -> None:
        self.host, self.requested_port = parse_otlp_spec(spec)
        self._on_line = on_line
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_event = threading.Event()
        self.bound_port: int = self.requested_port
        self.records_received: int = 0

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.bound_port}/v1/logs"

    def wait_ready(self, timeout: float = 2.0) -> bool:
        return self._ready.wait(timeout=timeout)

    def _build_server(self) -> ThreadingHTTPServer:
        receiver = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, _format: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                if self.path not in ("/v1/logs", "/"):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

                length_hdr = self.headers.get("Content-Length", "0")
                try:
                    length = int(length_hdr)
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
                    return
                if length < 0 or length > 10 * 1024 * 1024:
                    self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    return

                raw = self.rfile.read(length) if length > 0 else b"{}"
                if self.headers.get("Content-Encoding", "").lower() == "gzip":
                    try:
                        raw = gzip.decompress(raw)
                    except OSError:
                        self.send_error(HTTPStatus.BAD_REQUEST, "Invalid gzip payload")
                        return

                try:
                    payload = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid JSON payload")
                    return

                if not isinstance(payload, dict):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Expected JSON object")
                    return

                lines = parse_otlp_logs_payload(payload)
                receiver.records_received += len(lines)
                if receiver._on_line is not None:
                    for line in lines:
                        receiver._on_line(line.encode("utf-8"))

                resp_body = b'{"partialSuccess":{}}'
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                self.wfile.write(resp_body)

        server = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        server.daemon_threads = True
        self.bound_port = int(server.server_address[1])
        return server

    def start(self) -> str:
        """Start the OTLP receiver in a daemon background thread and return its URL."""
        if self._server is not None:
            return self.url
        self._stop_event.clear()
        server = self._build_server()
        self._server = server
        self._ready.set()
        self._thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="log-sonifier-otlp",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def serve_forever(self) -> None:
        """Bind and serve OTLP log requests until :meth:`stop` or KeyboardInterrupt."""
        self._stop_event.clear()
        server = self._build_server()
        self._server = server
        self._ready.set()
        try:
            server.serve_forever(poll_interval=0.1)
        finally:
            server.server_close()
            self._server = None

    def stop(self) -> None:
        """Shut down the OTLP HTTP server cleanly."""
        self._stop_event.set()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
