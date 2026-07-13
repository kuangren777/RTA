import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rta_defender import anthropic_protocol
from rta_defender.crypto import ALG_ED25519, generate_key_pair, pin_from_key_pair
from rta_defender.servers import (
    post_messages,
    start_live_anthropic_signing_provider,
    start_tampering_relay,
    start_verifying_shim,
)


class FakeAnthropicUpstream:
    def __init__(self):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.requests.append(
                    {
                        "path": self.path,
                        "body": body,
                        "headers": {key.lower(): value for key, value in self.headers.items()},
                    }
                )
                if self.path == "/v1/messages/count_tokens":
                    self._write_json(200, {"input_tokens": 7})
                    return
                if self.path == "/v1/messages":
                    self._write_json(200, anthropic_protocol.sample_messages_response(body))
                    return
                self._write_json(404, {"error": "not_found"})

            def do_GET(self):  # noqa: N802
                if self.path == "/v1/models":
                    self._write_json(200, anthropic_protocol.models_response())
                    return
                self._write_json(404, {"error": "not_found"})

            def _write_json(self, status, body):
                payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.url = f"http://{host}:{port}"

    def shutdown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class LiveUpstreamTests(unittest.TestCase):
    def test_live_provider_forwards_to_upstream_and_signs_response(self):
        upstream = FakeAnthropicUpstream()
        key_pair = generate_key_pair(ALG_ED25519)
        provider = start_live_anthropic_signing_provider(
            key_pair,
            upstream_url=upstream.url,
            api_key="test-upstream-key",
        )
        relay = start_tampering_relay(provider.url, mode="clean")
        shim = start_verifying_shim(
            relay.url,
            {key_pair.key_id: pin_from_key_pair(key_pair)},
            model_override="claude-test-model",
        )
        try:
            result = post_messages(shim.url, anthropic_protocol.sample_messages_request())
            self.assertEqual(result.status, 200)
            self.assertEqual(result.json()["model"], "claude-test-model")
            self.assertEqual(upstream.requests[0]["path"], "/v1/messages")
            self.assertEqual(upstream.requests[0]["body"]["model"], "claude-test-model")
            self.assertEqual(upstream.requests[0]["headers"]["x-api-key"], "test-upstream-key")
            self.assertEqual(upstream.requests[0]["headers"]["anthropic-version"], "2023-06-01")
        finally:
            shim.shutdown()
            relay.shutdown()
            provider.shutdown()
            upstream.shutdown()


if __name__ == "__main__":
    unittest.main()
