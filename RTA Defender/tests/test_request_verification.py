"""Query signing end-to-end: shim emits X-RPI-Request-Signature, sidecar verifies it."""

import json
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler

from rta_defender.crypto import ALG_ED25519, generate_key_pair, pin_from_key_pair
from rta_defender.openai_protocol import sample_chat_request
from rta_defender.provider_signing import PROTOCOL_OPENAI, sign_request, verify_signed_request
from rta_defender.servers import RPI_REQUEST_SIGNATURE_HEADER, _start_server, start_verifying_shim
from rta_defender.sign_service import start_sign_service


def _post(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:  # noqa: S310 - localhost test client.
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # non-2xx still carries a JSON body we assert on.
        return exc.code, json.loads(exc.read().decode("utf-8"))


class VerifyRequestEndpointTests(unittest.TestCase):
    def _service(self, with_client_pins=True):
        provider_kp = generate_key_pair(ALG_ED25519, key_id="prov-2027-01")
        self.client_kp = generate_key_pair(ALG_ED25519, key_id="client-2027-01")
        pins = {self.client_kp.key_id: pin_from_key_pair(self.client_kp)} if with_client_pins else None
        return start_sign_service(provider_kp, port=0, client_pins=pins)

    def test_valid_signature_verifies(self):
        service = self._service()
        try:
            request = sample_chat_request()
            sig = sign_request(protocol=PROTOCOL_OPENAI, sid="s", turn=2, request_body=request, key_pair=self.client_kp)
            status, body = _post(f"{service.url}/rpi/verify-request", {
                "protocol": "openai", "sid": "s", "turn": 2, "request_body": request, "signature": sig,
            })
            self.assertEqual(status, 200)
            self.assertTrue(body["ok"])
            self.assertEqual(body["key_id"], "client-2027-01")
        finally:
            service.shutdown()

    def test_tampered_body_fails_with_stable_code(self):
        service = self._service()
        try:
            request = sample_chat_request()
            sig = sign_request(protocol=PROTOCOL_OPENAI, sid="s", turn=2, request_body=request, key_pair=self.client_kp)
            tampered = dict(request, model="evil-model")
            status, body = _post(f"{service.url}/rpi/verify-request", {
                "protocol": "openai", "sid": "s", "turn": 2, "request_body": tampered, "signature": sig,
            })
            self.assertEqual(status, 200)
            self.assertFalse(body["ok"])
            self.assertEqual(body["code"], "request_tampered")
        finally:
            service.shutdown()

    def test_verify_disabled_without_client_pins(self):
        service = self._service(with_client_pins=False)
        try:
            status, body = _post(f"{service.url}/rpi/verify-request", {
                "protocol": "openai", "sid": "s", "turn": 0, "request_body": {}, "signature": "x",
            })
            self.assertEqual(status, 503)
            self.assertEqual(body["error"]["type"], "verify_unconfigured")
        finally:
            service.shutdown()


class ShimSignsQueryTests(unittest.TestCase):
    def test_shim_emits_verifiable_request_signature(self):
        captured = {}

        class Capture(BaseHTTPRequestHandler):
            def log_message(self, *_a):  # noqa: D401 - silence test server.
                pass

            def do_POST(self):  # noqa: N802 - stdlib name.
                captured["sig"] = self.headers.get(RPI_REQUEST_SIGNATURE_HEADER)
                length = int(self.headers.get("Content-Length", "0"))
                self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

        upstream = _start_server(Capture, port=0)
        client_kp = generate_key_pair(ALG_ED25519, key_id="client-2027-01")
        shim = start_verifying_shim(upstream.url, {}, client_key_pair=client_kp)
        try:
            request = sample_chat_request()
            _post(f"{shim.url}/v1/chat/completions", request)  # response verify will 502; we only need the sent header
            self.assertIsNotNone(captured.get("sig"), "shim did not emit a request signature")
            # The emitted signature must verify against the client pin over the sent body.
            binding = verify_signed_request(
                protocol=PROTOCOL_OPENAI, sid="local-session", turn=1, request_body=request,
                envelope=captured["sig"], pins={client_kp.key_id: pin_from_key_pair(client_kp)},
            )
            self.assertEqual(binding["typ"], "request")
        finally:
            shim.shutdown()
            upstream.shutdown()


if __name__ == "__main__":
    unittest.main()
