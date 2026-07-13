"""Optional local dashboard for configuring and observing RTA Defender."""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import anthropic_protocol, openai_protocol
from .crypto import ALG_ED25519, generate_key_pair, pin_from_key_pair
from .servers import (
    RunningServer,
    post_chat_completion,
    post_messages,
    start_live_anthropic_signing_provider,
    start_mock_provider,
    start_tampering_relay,
    start_verifying_shim,
)

MODE_CHOICES = {
    "clean",
    "tool_name",
    "tool_args",
    "tool_input",
    "finish_reason",
    "stop_reason",
    "inject_tool",
    "prose",
    "request_tamper",
    "replay",
    "missing_signature",
    "bad_signature",
    "unknown_key",
}

STRUCTURAL_TAMPER_MODES = {
    "tool_name",
    "tool_args",
    "tool_input",
    "finish_reason",
    "stop_reason",
    "inject_tool",
    "request_tamper",
    "replay",
    "missing_signature",
    "bad_signature",
    "unknown_key",
}


@dataclass
class ProbeEvent:
    id: int
    ts: float
    severity: str
    kind: str
    message: str
    protocol: str
    relay_mode: str
    status: int | None = None
    code: str | None = None
    latency_ms: float | None = None
    blocked: bool = False

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "ts": self.ts,
            "severity": self.severity,
            "kind": self.kind,
            "message": self.message,
            "protocol": self.protocol,
            "relayMode": self.relay_mode,
            "status": self.status,
            "code": self.code,
            "latencyMs": self.latency_ms,
            "blocked": self.blocked,
        }


@dataclass
class DashboardState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    provider: RunningServer | None = None
    relay: RunningServer | None = None
    shim: RunningServer | None = None
    protocol: str = "anthropic"
    provider_mode: str = "mock"
    relay_mode: str = "clean"
    stream: bool = False
    shim_port: int = 4000
    upstream_url: str = "https://api.anthropic.com"
    anthropic_version: str = "2023-06-01"
    model_override: str | None = None
    event_seq: int = 0
    events: list[ProbeEvent] = field(default_factory=list)
    probes: list[dict[str, Any]] = field(default_factory=list)
    started_at: float | None = None

    def _append_event(
        self,
        *,
        severity: str,
        kind: str,
        message: str,
        status: int | None = None,
        code: str | None = None,
        latency_ms: float | None = None,
        blocked: bool = False,
    ) -> ProbeEvent:
        self.event_seq += 1
        event = ProbeEvent(
            id=self.event_seq,
            ts=time.time(),
            severity=severity,
            kind=kind,
            message=message,
            protocol=self.protocol,
            relay_mode=self.relay_mode,
            status=status,
            code=code,
            latency_ms=latency_ms,
            blocked=blocked,
        )
        self.events.append(event)
        self.events = self.events[-100:]
        return event

    def start_chain(
        self,
        *,
        protocol: str,
        provider_mode: str,
        relay_mode: str,
        stream: bool,
        shim_port: int,
        upstream_url: str,
        upstream_api_key: str,
        anthropic_version: str,
        model_override: str | None,
    ) -> dict[str, Any]:
        if protocol not in {"openai", "anthropic"}:
            raise ValueError("unsupported protocol")
        if provider_mode not in {"mock", "live"}:
            raise ValueError("unsupported provider mode")
        if provider_mode == "live" and protocol != "anthropic":
            raise ValueError("live provider currently supports Anthropic only")
        if provider_mode == "live" and not upstream_api_key:
            raise ValueError("upstream API key is required for live provider")
        if relay_mode not in MODE_CHOICES:
            raise ValueError("unsupported relay mode")
        with self.lock:
            self._stop_chain_locked()
            self.protocol = protocol
            self.provider_mode = provider_mode
            self.relay_mode = relay_mode
            self.stream = bool(stream)
            self.shim_port = int(shim_port)
            self.upstream_url = upstream_url
            self.anthropic_version = anthropic_version
            self.model_override = model_override or None
            key_pair = generate_key_pair(ALG_ED25519)
            if provider_mode == "live":
                self.provider = start_live_anthropic_signing_provider(
                    key_pair,
                    upstream_url=upstream_url,
                    api_key=upstream_api_key,
                    anthropic_version=anthropic_version,
                )
            else:
                self.provider = start_mock_provider(key_pair)
            self.relay = start_tampering_relay(self.provider.url, mode=relay_mode)
            self.shim = start_verifying_shim(
                self.relay.url,
                {key_pair.key_id: pin_from_key_pair(key_pair)},
                port=self.shim_port,
                model_override=self.model_override,
            )
            self.started_at = time.time()
            self._append_event(
                severity="ok",
                kind="chain",
                message="Defense chain started",
            )
            return self.status()

    def stop_chain(self) -> dict[str, Any]:
        with self.lock:
            stopped = self._stop_chain_locked()
            if stopped:
                self._append_event(severity="warn", kind="chain", message="Defense chain stopped")
            return self.status()

    def _stop_chain_locked(self) -> bool:
        stopped = False
        for server_name in ["shim", "relay", "provider"]:
            server = getattr(self, server_name)
            if server is not None:
                server.shutdown()
                setattr(self, server_name, None)
                stopped = True
        if stopped:
            self.started_at = None
        return stopped

    def run_probe(self) -> dict[str, Any]:
        with self.lock:
            if self.shim is None:
                event = self._append_event(
                    severity="warn",
                    kind="probe",
                    message="No running chain",
                )
                return {"ok": False, "event": event.to_json(), "status": self.status()}
            shim_url = self.shim.url
            protocol = self.protocol
            relay_mode = self.relay_mode
            stream = self.stream

        if protocol == "anthropic":
            request = anthropic_protocol.sample_messages_request(stream=stream)
            send = lambda: post_messages(shim_url, request, headers={"X-Claude-Code-Session-Id": "dashboard-session"})
        else:
            request = openai_protocol.sample_chat_request()
            send = lambda: post_chat_completion(shim_url, request)

        started = time.perf_counter()
        result = send()
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        blocked = result.status == 502
        code = None
        if result.headers.get("Content-Type", "").startswith("application/json"):
            body = result.json()
            code = body.get("error", {}).get("code") if isinstance(body, dict) else None

        severity = "ok"
        message = "Clean response passed"
        if blocked:
            severity = "alert"
            message = "Tampering blocked before execution"
        elif relay_mode in STRUCTURAL_TAMPER_MODES:
            severity = "alert"
            message = "Structural tampering was not blocked"
        elif relay_mode == "prose":
            severity = "warn"
            message = "Prose-only change passed boundary check"

        with self.lock:
            event = self._append_event(
                severity=severity,
                kind="probe",
                message=message,
                status=result.status,
                code=code,
                latency_ms=latency_ms,
                blocked=blocked,
            )
            self.probes.append(
                {
                    "id": event.id,
                    "ts": event.ts,
                    "latencyMs": latency_ms,
                    "blocked": blocked,
                    "status": result.status,
                    "mode": relay_mode,
                    "protocol": protocol,
                }
            )
            self.probes = self.probes[-60:]
            return {"ok": True, "event": event.to_json(), "status": self.status()}

    def status(self) -> dict[str, Any]:
        running = self.shim is not None
        total = len(self.probes)
        blocked = sum(1 for item in self.probes if item["blocked"])
        alerts = [event for event in self.events if event.severity == "alert"]
        latencies = [item["latencyMs"] for item in self.probes if item.get("latencyMs") is not None]
        avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0
        uptime = round(time.time() - self.started_at, 1) if self.started_at else 0
        return {
            "running": running,
            "protocol": self.protocol,
            "providerMode": self.provider_mode,
            "relayMode": self.relay_mode,
            "stream": self.stream,
            "shimPort": self.shim_port,
            "upstreamUrl": self.upstream_url if self.provider_mode == "live" else None,
            "modelOverride": self.model_override,
            "endpoints": {
                "provider": self.provider.url if self.provider else None,
                "relay": self.relay.url if self.relay else None,
                "shim": self.shim.url if self.shim else None,
            },
            "uptimeSec": uptime,
            "summary": {
                "totalProbes": total,
                "blocked": blocked,
                "passed": total - blocked,
                "alerts": len(alerts),
                "avgLatencyMs": avg_latency,
            },
            "series": self.probes[-30:],
            "events": [event.to_json() for event in reversed(self.events[-30:])],
        }


class DashboardServer:
    def __init__(self, *, host: str = "127.0.0.1", port: int = 8080):
        self.state = DashboardState()
        self.static_root = Path(__file__).with_name("web").resolve()

        state = self.state
        static_root = self.static_root

        class Handler(BaseHTTPRequestHandler):
            server_version = "RTADashboard/1.0"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/" or self.path == "/index.html":
                    self._write_static(static_root / "index.html")
                    return
                if self.path == "/api/status":
                    self._write_json(200, state.status())
                    return
                if self.path.startswith("/static/"):
                    name = self.path.removeprefix("/static/")
                    self._write_static(static_root / name)
                    return
                self._write_json(404, {"error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                try:
                    body = self._read_body()
                    if self.path == "/api/start":
                        payload = state.start_chain(
                            protocol=str(body.get("protocol", "anthropic")),
                            provider_mode=str(body.get("providerMode", "mock")),
                            relay_mode=str(body.get("relayMode", "clean")),
                            stream=bool(body.get("stream", False)),
                            shim_port=int(body.get("shimPort", 4000)),
                            upstream_url=str(body.get("upstreamUrl", "https://api.anthropic.com")),
                            upstream_api_key=str(body.get("upstreamApiKey", "")),
                            anthropic_version=str(body.get("anthropicVersion", "2023-06-01")),
                            model_override=str(body.get("model", "")).strip() or None,
                        )
                        self._write_json(200, payload)
                        return
                    if self.path == "/api/stop":
                        self._write_json(200, state.stop_chain())
                        return
                    if self.path == "/api/probe":
                        self._write_json(200, state.run_probe())
                        return
                    self._write_json(404, {"error": "not_found"})
                except OSError as exc:
                    self._write_json(409, {"error": "port_or_server_error", "message": str(exc)})
                except Exception as exc:  # noqa: BLE001 - user-facing control API.
                    self._write_json(400, {"error": "bad_request", "message": str(exc)})

            def _read_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                if not raw:
                    return {}
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                return body

            def _write_json(self, status: int, body: dict[str, Any]) -> None:
                payload = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _write_static(self, path: Path) -> None:
                if not path.is_file() or static_root not in path.resolve().parents:
                    self._write_json(404, {"error": "not_found"})
                    return
                content = path.read_bytes()
                content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        selected_host, selected_port = self.httpd.server_address
        self.url = f"http://{selected_host}:{selected_port}"

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def shutdown(self) -> None:
        self.state.stop_chain()
        self.httpd.shutdown()
        self.httpd.server_close()
