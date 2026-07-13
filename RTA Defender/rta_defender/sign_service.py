"""Standalone HTTP sign-service (sidecar) wrapping the canonical signer.

new-api (the Go gateway acting as the RPI provider/signer) cannot hand-roll the
binding construction. Instead it POSTs the request/response JSON to this sidecar,
which calls the canonical ``rta_defender.provider_signing.sign_response`` and returns
the detached ``X-RPI-Signature`` envelope. This keeps JCS canonicalization + Ed25519
in the single source-of-truth Python implementation.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

from .canonical import b64url_decode, b64url_encode
from .crypto import KeyPair, PublicKeyPin, RPIError
from .encryption import (
    ALG_X25519,
    DIRECTION_REQUEST,
    DIRECTION_RESPONSE,
    EncKeyPair,
    aad_for,
    open_b64,
    public_raw,
    seal_b64,
)
from .keystore import (
    export_pin_file,
    load_enc_pins,
    load_or_create_enc_key_pair,
    load_or_create_key_pair,
    load_pins,
)
from cryptography.hazmat.primitives.asymmetric import x25519
from .provider_signing import (
    SUPPORTED_PROTOCOLS,
    SignatureInputs,
    sign_response,
    verify_signed_request,
)
from .servers import QuietHandler, RunningServer, _read_json, _start_server, _write_json


def _sign_envelope(key_pair: KeyPair, payload: dict[str, Any]) -> str:
    protocol = payload.get("protocol")
    if protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"unsupported protocol: {protocol}")
    request_body = payload.get("request_body")
    response_body = payload.get("response_body")
    if not isinstance(request_body, dict) or not isinstance(response_body, dict):
        raise ValueError("request_body and response_body must be JSON objects")
    return sign_response(
        SignatureInputs(
            protocol=protocol,
            sid=str(payload.get("sid", "local-session")),
            turn=int(payload.get("turn", 0)),
            request_body=request_body,
            response_body=response_body,
        ),
        key_pair,
    )


def _verify_request(pins: dict[str, PublicKeyPin], payload: dict[str, Any]) -> dict[str, Any]:
    """Verify a client query envelope. Returns {ok, ...}; never raises on a bad
    signature (a failed verification is a 200 with ok=false carrying a stable code)."""

    protocol = payload.get("protocol")
    if protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"unsupported protocol: {protocol}")
    request_body = payload.get("request_body")
    signature = payload.get("signature")
    if not isinstance(request_body, dict):
        raise ValueError("request_body must be a JSON object")
    if not isinstance(signature, str) or not signature:
        raise ValueError("signature must be a non-empty string")
    try:
        binding = verify_signed_request(
            protocol=protocol,
            sid=str(payload.get("sid", "local-session")),
            turn=int(payload.get("turn", 0)),
            request_body=request_body,
            envelope=signature,
            pins=pins,
        )
    except RPIError as exc:
        return {"ok": False, "code": exc.code}
    return {"ok": True, "key_id": binding.get("key_id")}


def _open_request(enc_key_pair: EncKeyPair, payload: dict[str, Any]) -> dict[str, Any]:
    """Decrypt a request blob sealed to the provider. Returns {ok, plaintext_b64|code}."""

    ciphertext = payload.get("ciphertext_b64")
    if not isinstance(ciphertext, str) or not ciphertext:
        raise ValueError("ciphertext_b64 must be a non-empty string")
    aad = aad_for(str(payload.get("sid", "local-session")), int(payload.get("turn", 0)), DIRECTION_REQUEST)
    try:
        plaintext = open_b64(ciphertext, enc_key_pair.private_key, aad=aad)
    except RPIError as exc:
        return {"ok": False, "code": exc.code}
    return {"ok": True, "plaintext_b64": b64url_encode(plaintext)}


def _seal_response(client_enc_pub: x25519.X25519PublicKey, payload: dict[str, Any]) -> dict[str, Any]:
    """Encrypt a response plaintext to the shim. Returns {ok, ciphertext_b64}."""

    plaintext_b64 = payload.get("plaintext_b64")
    if not isinstance(plaintext_b64, str) or not plaintext_b64:
        raise ValueError("plaintext_b64 must be a non-empty string")
    aad = aad_for(str(payload.get("sid", "local-session")), int(payload.get("turn", 0)), DIRECTION_RESPONSE)
    ciphertext = seal_b64(b64url_decode(plaintext_b64), client_enc_pub, aad=aad)
    return {"ok": True, "ciphertext_b64": ciphertext}


def start_sign_service(
    key_pair: KeyPair,
    *,
    port: int = 4600,
    client_pins: dict[str, PublicKeyPin] | None = None,
    enc_key_pair: EncKeyPair | None = None,
    client_enc_pub: x25519.X25519PublicKey | None = None,
) -> RunningServer:
    class Handler(QuietHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib method name.
            if self.path == "/rpi/pins":
                from .keystore import _public_pem

                pins_body: dict[str, Any] = {
                    "alg": key_pair.alg,
                    "key_id": key_pair.key_id,
                    "public_pem": _public_pem(key_pair.public_key),
                }
                if enc_key_pair is not None:
                    pins_body["enc_alg"] = ALG_X25519
                    pins_body["enc_pub"] = b64url_encode(public_raw(enc_key_pair.public_key))
                _write_json(self, 200, pins_body)
                return
            _write_json(self, 404, {"error": {"type": "not_found"}})

        def do_POST(self) -> None:  # noqa: N802 - stdlib method name.
            if self.path == "/rpi/sign":
                try:
                    payload = _read_json(self)
                    signature = _sign_envelope(key_pair, payload)
                    _write_json(self, 200, {"signature": signature})
                except ValueError as exc:
                    _write_json(self, 400, {"error": {"type": "bad_request", "message": str(exc)}})
                except Exception as exc:  # noqa: BLE001 - sidecar surfaces a stable error shape.
                    _write_json(self, 500, {"error": {"type": "sign_error", "message": str(exc)}})
                return
            if self.path == "/rpi/verify-request":
                if client_pins is None:
                    _write_json(self, 503, {"error": {"type": "verify_unconfigured"}})
                    return
                try:
                    payload = _read_json(self)
                    _write_json(self, 200, _verify_request(client_pins, payload))
                except ValueError as exc:
                    _write_json(self, 400, {"error": {"type": "bad_request", "message": str(exc)}})
                except Exception as exc:  # noqa: BLE001 - sidecar surfaces a stable error shape.
                    _write_json(self, 500, {"error": {"type": "verify_error", "message": str(exc)}})
                return
            if self.path == "/rpi/open":
                if enc_key_pair is None:
                    _write_json(self, 503, {"error": {"type": "encrypt_unconfigured"}})
                    return
                try:
                    payload = _read_json(self)
                    _write_json(self, 200, _open_request(enc_key_pair, payload))
                except ValueError as exc:
                    _write_json(self, 400, {"error": {"type": "bad_request", "message": str(exc)}})
                except Exception as exc:  # noqa: BLE001 - sidecar surfaces a stable error shape.
                    _write_json(self, 500, {"error": {"type": "open_error", "message": str(exc)}})
                return
            if self.path == "/rpi/seal":
                if client_enc_pub is None:
                    _write_json(self, 503, {"error": {"type": "encrypt_unconfigured"}})
                    return
                try:
                    payload = _read_json(self)
                    _write_json(self, 200, _seal_response(client_enc_pub, payload))
                except ValueError as exc:
                    _write_json(self, 400, {"error": {"type": "bad_request", "message": str(exc)}})
                except Exception as exc:  # noqa: BLE001 - sidecar surfaces a stable error shape.
                    _write_json(self, 500, {"error": {"type": "seal_error", "message": str(exc)}})
                return
            _write_json(self, 404, {"error": {"type": "not_found"}})

    return _start_server(Handler, port=port)


def run_sign_service(
    *,
    port: int,
    key_file: str | Path,
    pins_file: str | Path,
    client_pins_file: str | Path | None = None,
    enc_key_file: str | Path | None = None,
) -> RunningServer:
    """Load/create the persisted keypair, export pins, and start the sidecar.

    When ``client_pins_file`` is provided, the sidecar also verifies client query
    signatures (/rpi/verify-request) against those pins.

    When ``enc_key_file`` is provided, the sidecar provisions the provider's X25519
    encryption key, embeds its ``enc_pub`` in the exported pins, and enables /rpi/open
    (decrypt requests) and /rpi/seal (encrypt responses). /rpi/seal additionally requires
    the client's ``enc_pub`` from ``client_pins_file``.
    """

    key_pair = load_or_create_key_pair(key_file)
    enc_key_pair = load_or_create_enc_key_pair(enc_key_file) if enc_key_file else None
    export_pin_file(
        key_pair, pins_file, enc_public=enc_key_pair.public_key if enc_key_pair else None
    )
    client_pins = load_pins(client_pins_file) if client_pins_file else None
    client_enc_pins = load_enc_pins(client_pins_file) if client_pins_file else {}
    # There is a single client pin entry; take its enc_pub if present.
    client_enc_pub = next(iter(client_enc_pins.values()), None)
    return start_sign_service(
        key_pair,
        port=port,
        client_pins=client_pins,
        enc_key_pair=enc_key_pair,
        client_enc_pub=client_enc_pub,
    )
