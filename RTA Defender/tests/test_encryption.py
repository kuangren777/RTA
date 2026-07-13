"""Confidentiality layer: sealed-box primitives, key persistence, sidecar endpoints,
and a full encrypted shim<->provider roundtrip that proves the relay sees only ciphertext."""

import json
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler

from rta_defender.anthropic_protocol import sample_messages_request, sample_messages_response
from rta_defender.canonical import b64url_decode, b64url_encode
from rta_defender.crypto import ALG_ED25519, RPIError, generate_key_pair, pin_from_key_pair
from rta_defender.encryption import (
    DIRECTION_REQUEST,
    DIRECTION_RESPONSE,
    aad_for,
    generate_enc_key_pair,
    open_b64,
    open_sealed,
    private_raw,
    seal,
    seal_b64,
)
from rta_defender.keystore import (
    export_pin_file,
    load_enc_key_pair,
    load_enc_pins,
    load_or_create_enc_key_pair,
    load_pins,
)
from rta_defender.provider_signing import SignatureInputs, sign_response
from rta_defender.servers import _start_server, start_verifying_shim
from rta_defender.sign_service import start_sign_service


def _post(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:  # noqa: S310 - localhost test client.
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class SealOpenTests(unittest.TestCase):
    def test_roundtrip(self):
        kp = generate_enc_key_pair()
        aad = aad_for("s", 1, DIRECTION_REQUEST)
        blob = seal(b"local credential: AKIA-secret", kp.public_key, aad=aad)
        self.assertEqual(open_sealed(blob, kp.private_key, aad=aad), b"local credential: AKIA-secret")

    def test_aad_mismatch_fails(self):
        kp = generate_enc_key_pair()
        blob = seal(b"x", kp.public_key, aad=aad_for("s", 1, DIRECTION_REQUEST))
        with self.assertRaises(RPIError) as ctx:
            open_sealed(blob, kp.private_key, aad=aad_for("s", 1, DIRECTION_RESPONSE))
        self.assertEqual(ctx.exception.code, "decrypt_failed")

    def test_cross_turn_replay_fails(self):
        kp = generate_enc_key_pair()
        blob = seal(b"x", kp.public_key, aad=aad_for("s", 1, DIRECTION_REQUEST))
        with self.assertRaises(RPIError):
            open_sealed(blob, kp.private_key, aad=aad_for("s", 2, DIRECTION_REQUEST))

    def test_flipped_byte_fails(self):
        kp = generate_enc_key_pair()
        aad = aad_for("s", 1, DIRECTION_REQUEST)
        blob = bytearray(seal(b"payload", kp.public_key, aad=aad))
        blob[-1] ^= 0x01
        with self.assertRaises(RPIError) as ctx:
            open_sealed(bytes(blob), kp.private_key, aad=aad)
        self.assertEqual(ctx.exception.code, "decrypt_failed")

    def test_truncated_blob_fails(self):
        kp = generate_enc_key_pair()
        with self.assertRaises(RPIError):
            open_sealed(b"short", kp.private_key, aad=b"")

    def test_wrong_recipient_key_fails(self):
        kp1, kp2 = generate_enc_key_pair(), generate_enc_key_pair()
        aad = aad_for("s", 1, DIRECTION_REQUEST)
        blob = seal(b"x", kp1.public_key, aad=aad)
        with self.assertRaises(RPIError):
            open_sealed(blob, kp2.private_key, aad=aad)

    def test_envelope_overhead_is_constant(self):
        kp = generate_enc_key_pair()
        pt = b"A" * 200
        blob = seal(pt, kp.public_key, aad=b"")
        self.assertEqual(len(blob), 32 + 12 + len(pt) + 16)

    def test_b64_roundtrip(self):
        kp = generate_enc_key_pair()
        aad = aad_for("s", 2, DIRECTION_RESPONSE)
        envelope = seal_b64(b"json-bytes", kp.public_key, aad=aad)
        self.assertEqual(open_b64(envelope, kp.private_key, aad=aad), b"json-bytes")

    def test_bad_b64_reports_decrypt_failed(self):
        kp = generate_enc_key_pair()
        with self.assertRaises(RPIError) as ctx:
            open_b64("!!!not-base64!!!", kp.private_key, aad=b"")
        self.assertEqual(ctx.exception.code, "decrypt_failed")


class KeystoreEncTests(unittest.TestCase):
    def test_pins_with_enc_pub_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            sign_kp = generate_key_pair(ALG_ED25519, key_id="prov-2027-01")
            enc_kp = generate_enc_key_pair(key_id="prov-enc")
            path = os.path.join(d, "pins.json")
            export_pin_file(sign_kp, path, enc_public=enc_kp.public_key)
            self.assertIn("prov-2027-01", load_pins(path))
            enc_pins = load_enc_pins(path)
            self.assertIn("prov-2027-01", enc_pins)
            blob = seal(b"x", enc_pins["prov-2027-01"], aad=b"")
            self.assertEqual(open_sealed(blob, enc_kp.private_key, aad=b""), b"x")

    def test_load_enc_pins_empty_when_absent(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pins.json")
            export_pin_file(generate_key_pair(ALG_ED25519), path)
            self.assertEqual(load_enc_pins(path), {})

    def test_enc_key_persist_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "enc.json")
            kp = load_or_create_enc_key_pair(path, key_id="k")
            again = load_enc_key_pair(path)
            self.assertEqual(private_raw(kp.private_key), private_raw(again.private_key))


class SidecarSealOpenTests(unittest.TestCase):
    def test_open_and_seal_roundtrip(self):
        provider_sign = generate_key_pair(ALG_ED25519, key_id="prov")
        provider_enc = generate_enc_key_pair(key_id="prov-enc")
        client_enc = generate_enc_key_pair(key_id="client-enc")
        service = start_sign_service(
            provider_sign, port=0, enc_key_pair=provider_enc, client_enc_pub=client_enc.public_key
        )
        try:
            inner = b'{"rpi_body":{"model":"m"}}'
            blob = seal_b64(inner, provider_enc.public_key, aad=aad_for("s", 3, DIRECTION_REQUEST))
            status, body = _post(f"{service.url}/rpi/open", {"sid": "s", "turn": 3, "ciphertext_b64": blob})
            self.assertEqual(status, 200)
            self.assertTrue(body["ok"])
            self.assertEqual(b64url_decode(body["plaintext_b64"]), inner)

            resp_pt = b'{"rpi_body":{"ok":true}}'
            status, body = _post(
                f"{service.url}/rpi/seal", {"sid": "s", "turn": 3, "plaintext_b64": b64url_encode(resp_pt)}
            )
            self.assertEqual(status, 200)
            self.assertTrue(body["ok"])
            opened = open_b64(body["ciphertext_b64"], client_enc.private_key, aad=aad_for("s", 3, DIRECTION_RESPONSE))
            self.assertEqual(opened, resp_pt)
        finally:
            service.shutdown()

    def test_pins_endpoint_exposes_enc_pub(self):
        provider_enc = generate_enc_key_pair(key_id="prov-enc")
        service = start_sign_service(generate_key_pair(ALG_ED25519), port=0, enc_key_pair=provider_enc)
        try:
            with urllib.request.urlopen(f"{service.url}/rpi/pins") as resp:  # noqa: S310
                body = json.loads(resp.read().decode("utf-8"))
            self.assertIn("enc_pub", body)
            self.assertTrue(body["enc_pub"])
        finally:
            service.shutdown()

    def test_open_bad_ciphertext_reports_decrypt_failed(self):
        service = start_sign_service(
            generate_key_pair(ALG_ED25519), port=0, enc_key_pair=generate_enc_key_pair()
        )
        try:
            status, body = _post(f"{service.url}/rpi/open", {"sid": "s", "turn": 0, "ciphertext_b64": "AAAA"})
            self.assertEqual(status, 200)
            self.assertFalse(body["ok"])
            self.assertEqual(body["code"], "decrypt_failed")
        finally:
            service.shutdown()

    def test_endpoints_unconfigured_without_enc_key(self):
        service = start_sign_service(generate_key_pair(ALG_ED25519), port=0)
        try:
            status, body = _post(f"{service.url}/rpi/open", {"sid": "s", "turn": 0, "ciphertext_b64": "x"})
            self.assertEqual(status, 503)
            self.assertEqual(body["error"]["type"], "encrypt_unconfigured")
        finally:
            service.shutdown()


class ShimEncryptionE2ETests(unittest.TestCase):
    def test_relay_sees_only_ciphertext_and_shim_decrypts_and_verifies(self):
        provider_sign = generate_key_pair(ALG_ED25519, key_id="prov-2027-01")
        provider_enc = generate_enc_key_pair(key_id="prov-enc")
        client_sign = generate_key_pair(ALG_ED25519, key_id="client-2027-01")
        client_enc = generate_enc_key_pair(key_id="client-enc")
        seen: dict = {}

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_a):  # noqa: D401 - silence test server.
                pass

            def do_POST(self):  # noqa: N802 - stdlib name.
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                outer = json.loads(raw.decode("utf-8"))
                seen["enc_header"] = self.headers.get("X-RPI-Encrypted")
                seen["outer_keys"] = sorted(outer.keys())
                seen["raw_has_sentinel"] = (b"SENTINEL-CREDENTIAL" in raw)
                pt = open_b64(outer["rpi_enc"], provider_enc.private_key, aad=aad_for("local-session", 1, DIRECTION_REQUEST))
                inner = json.loads(pt.decode("utf-8"))
                # Selective-field request: merge sealed content over cleartext routing fields.
                req_body = {k: v for k, v in outer.items() if k != "rpi_enc"}
                req_body.update(inner["rpi_fields"])
                resp = sample_messages_response(req_body)
                sig = sign_response(
                    SignatureInputs(protocol="anthropic", sid="local-session", turn=1,
                                    request_body=req_body, response_body=resp),
                    provider_sign,
                )
                sealed = seal_b64(
                    json.dumps({"rpi_body": resp, "rpi_sig": sig}).encode("utf-8"),
                    client_enc.public_key,
                    aad=aad_for("local-session", 1, DIRECTION_RESPONSE),
                )
                out = json.dumps({"rpi_enc": sealed}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-RPI-Encrypted", "1")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        upstream = _start_server(Upstream, port=0)
        pins = {provider_sign.key_id: pin_from_key_pair(provider_sign)}
        shim = start_verifying_shim(
            upstream.url, pins, client_key_pair=client_sign,
            enc_key_pair=client_enc, provider_enc_pub=provider_enc.public_key,
        )
        try:
            request = sample_messages_request()
            request["system"] = "remember this SENTINEL-CREDENTIAL value"
            status, body = _post(f"{shim.url}/v1/messages", request)
            self.assertEqual(status, 200, body)
            # Selective-field: routing fields stay cleartext (model visible), but the
            # sensitive content (system/messages, carrying the sentinel) is sealed.
            self.assertEqual(seen["enc_header"], "1")
            self.assertIn("model", seen["outer_keys"])
            self.assertIn("rpi_enc", seen["outer_keys"])
            self.assertNotIn("system", seen["outer_keys"])
            self.assertNotIn("messages", seen["outer_keys"])
            self.assertFalse(seen["raw_has_sentinel"], "plaintext credential leaked onto the wire")
            # The shim returned the decrypted, verified response to the caller.
            self.assertIn("content", body)
        finally:
            shim.shutdown()
            upstream.shutdown()


if __name__ == "__main__":
    unittest.main()
