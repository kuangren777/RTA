"""Signing, verification, binding, and envelope helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa

from .canonical import b64url_decode, b64url_encode, canonical_bytes


ALG_ED25519 = "Ed25519"
ALG_ECDSA_P256 = "ECDSA-P256"
ALG_RSA_3072 = "RSA-3072"
SUPPORTED_ALGS = {ALG_ED25519, ALG_ECDSA_P256, ALG_RSA_3072}


class RPIError(Exception):
    """Base exception carrying a stable error code for HTTP responses."""

    def __init__(self, code: str, message: str | None = None):
        super().__init__(message or code)
        self.code = code


@dataclass(frozen=True)
class KeyPair:
    alg: str
    key_id: str
    private_key: Any
    public_key: Any


@dataclass(frozen=True)
class PublicKeyPin:
    alg: str
    key_id: str
    public_key: Any


def generate_key_pair(alg: str = ALG_ED25519, key_id: str = "prov-2027-01") -> KeyPair:
    if alg == ALG_ED25519:
        private_key = ed25519.Ed25519PrivateKey.generate()
    elif alg == ALG_ECDSA_P256:
        private_key = ec.generate_private_key(ec.SECP256R1())
    elif alg == ALG_RSA_3072:
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    else:
        raise ValueError(f"unsupported algorithm: {alg}")
    return KeyPair(alg=alg, key_id=key_id, private_key=private_key, public_key=private_key.public_key())


def pin_from_key_pair(key_pair: KeyPair) -> PublicKeyPin:
    return PublicKeyPin(alg=key_pair.alg, key_id=key_pair.key_id, public_key=key_pair.public_key)


def sign_bytes(key_pair: KeyPair, payload: bytes) -> bytes:
    if key_pair.alg == ALG_ED25519:
        return key_pair.private_key.sign(payload)
    if key_pair.alg == ALG_ECDSA_P256:
        return key_pair.private_key.sign(payload, ec.ECDSA(hashes.SHA256()))
    if key_pair.alg == ALG_RSA_3072:
        return key_pair.private_key.sign(payload, padding.PKCS1v15(), hashes.SHA256())
    raise ValueError(f"unsupported algorithm: {key_pair.alg}")


def verify_bytes(pin: PublicKeyPin, payload: bytes, signature: bytes) -> None:
    try:
        if pin.alg == ALG_ED25519:
            pin.public_key.verify(signature, payload)
            return
        if pin.alg == ALG_ECDSA_P256:
            pin.public_key.verify(signature, payload, ec.ECDSA(hashes.SHA256()))
            return
        if pin.alg == ALG_RSA_3072:
            pin.public_key.verify(signature, payload, padding.PKCS1v15(), hashes.SHA256())
            return
    except InvalidSignature as exc:
        raise RPIError("bad_signature") from exc
    raise RPIError("unsupported_alg")


def make_binding(
    *,
    alg: str,
    key_id: str,
    sid: str,
    turn: int,
    req_hash: str,
    c_hash: str,
    protocol: str = "generic",
) -> dict[str, Any]:
    if alg not in SUPPORTED_ALGS:
        raise ValueError(f"unsupported algorithm: {alg}")
    return {
        "v": 1,
        "alg": alg,
        "key_id": key_id,
        "protocol": protocol,
        "sid": sid,
        "turn": int(turn),
        "req_hash": req_hash,
        "c_hash": c_hash,
    }


def create_envelope(binding: dict[str, Any], key_pair: KeyPair) -> str:
    payload = canonical_bytes(binding)
    signature = sign_bytes(key_pair, payload)
    return f"{b64url_encode(payload)}.{b64url_encode(signature)}"


def parse_envelope(envelope: str) -> tuple[dict[str, Any], bytes]:
    import json

    try:
        binding_part, sig_part = envelope.split(".", 1)
        binding = json.loads(b64url_decode(binding_part).decode("utf-8"))
        signature = b64url_decode(sig_part)
    except Exception as exc:  # noqa: BLE001 - convert all parse failures to stable code.
        raise RPIError("bad_envelope") from exc
    if not isinstance(binding, dict):
        raise RPIError("bad_envelope")
    return binding, signature


def verify_envelope(envelope: str, pins: dict[str, PublicKeyPin]) -> dict[str, Any]:
    binding, signature = parse_envelope(envelope)
    key_id = binding.get("key_id")
    alg = binding.get("alg")
    if not isinstance(key_id, str) or not isinstance(alg, str):
        raise RPIError("bad_envelope")
    pin = pins.get(key_id)
    if pin is None:
        raise RPIError("unknown_key")
    if pin.alg != alg:
        raise RPIError("alg_mismatch")
    verify_bytes(pin, canonical_bytes(binding), signature)
    return binding
