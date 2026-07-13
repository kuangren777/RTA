"""Confidentiality layer for the shim <-> new-api hop (E2E around the relay).

Signing (``crypto.py`` / ``provider_signing.py``) gives *integrity*: the relay can be
caught tampering, but it still reads every byte in cleartext. This module adds
*confidentiality* so the untrusted relay only ever forwards an opaque blob.

Scheme: per-message hybrid ECIES / sealed-box. The sender generates an ephemeral X25519
keypair, does ECDH against the recipient's static X25519 public key, derives a key with
HKDF-SHA256, and encrypts the plaintext with ChaCha20-Poly1305. The session/turn/direction
is bound as AEAD associated data so a captured ciphertext cannot be spliced across
directions or replayed across turns. Per-message ephemerals give forward secrecy and keep
the design stateless (no handshake), which fits the HTTP request/response shape.

Wire blob (before base64url):  eph_pub[32] || nonce[12] || ciphertext||tag

This is intentionally separate from the signing key: an endpoint has one Ed25519 signing
key (authenticity + the semantic ``c_hash`` binding) and one X25519 encryption key
(confidentiality). The two layers are orthogonal and independently toggleable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .canonical import b64url_decode, b64url_encode
from .crypto import RPIError

ALG_X25519 = "X25519-ChaCha20Poly1305"

_EPH_LEN = 32
_NONCE_LEN = 12
_HKDF_INFO = b"rta-rpi-enc-v1"

# Directions used to build AEAD associated data. A request ciphertext and a response
# ciphertext for the same (sid, turn) derive different AAD, so the relay cannot replay one
# as the other.
DIRECTION_REQUEST = "request"
DIRECTION_RESPONSE = "response"


@dataclass(frozen=True)
class EncKeyPair:
    """An X25519 keypair used for sealing/opening (distinct from the signing KeyPair)."""

    key_id: str
    private_key: x25519.X25519PrivateKey
    public_key: x25519.X25519PublicKey


def generate_enc_key_pair(key_id: str = "enc-2027-01") -> EncKeyPair:
    private_key = x25519.X25519PrivateKey.generate()
    return EncKeyPair(key_id=key_id, private_key=private_key, public_key=private_key.public_key())


def public_raw(public_key: x25519.X25519PublicKey) -> bytes:
    """Raw 32-byte X25519 public key, suitable for pinning."""

    from cryptography.hazmat.primitives import serialization

    return public_key.public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )


def public_from_raw(raw: bytes) -> x25519.X25519PublicKey:
    return x25519.X25519PublicKey.from_public_bytes(raw)


def private_raw(private_key: x25519.X25519PrivateKey) -> bytes:
    """Raw 32-byte X25519 private key, for at-rest persistence."""

    from cryptography.hazmat.primitives import serialization

    return private_key.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )


def private_from_raw(raw: bytes) -> x25519.X25519PrivateKey:
    return x25519.X25519PrivateKey.from_private_bytes(raw)


def aad_for(sid: str, turn: int, direction: str) -> bytes:
    """Associated data binding a ciphertext to its session, turn, and direction."""

    return f"{sid}|{int(turn)}|{direction}".encode("utf-8")


def _derive_key(shared: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_HKDF_INFO).derive(shared)


def seal(plaintext: bytes, recipient_pub: x25519.X25519PublicKey, *, aad: bytes) -> bytes:
    """Encrypt ``plaintext`` to ``recipient_pub``. Returns the raw wire blob."""

    ephemeral = x25519.X25519PrivateKey.generate()
    shared = ephemeral.exchange(recipient_pub)
    key = _derive_key(shared)
    nonce = os.urandom(_NONCE_LEN)
    ciphertext = ChaCha20Poly1305(key).encrypt(nonce, plaintext, aad)
    return public_raw(ephemeral.public_key()) + nonce + ciphertext


def open_sealed(blob: bytes, recipient_priv: x25519.X25519PrivateKey, *, aad: bytes) -> bytes:
    """Decrypt a wire blob with the recipient's private key.

    Raises ``RPIError('decrypt_failed')`` on any malformed blob or AEAD tag failure
    (including a relay flipping a byte or replaying a different direction/turn).
    """

    if len(blob) < _EPH_LEN + _NONCE_LEN:
        raise RPIError("decrypt_failed")
    eph_raw = blob[:_EPH_LEN]
    nonce = blob[_EPH_LEN : _EPH_LEN + _NONCE_LEN]
    ciphertext = blob[_EPH_LEN + _NONCE_LEN :]
    try:
        shared = recipient_priv.exchange(public_from_raw(eph_raw))
        key = _derive_key(shared)
        return ChaCha20Poly1305(key).decrypt(nonce, ciphertext, aad)
    except (InvalidTag, ValueError) as exc:
        raise RPIError("decrypt_failed") from exc


def seal_b64(plaintext: bytes, recipient_pub: x25519.X25519PublicKey, *, aad: bytes) -> str:
    return b64url_encode(seal(plaintext, recipient_pub, aad=aad))


def open_b64(blob_b64: str, recipient_priv: x25519.X25519PrivateKey, *, aad: bytes) -> bytes:
    try:
        blob = b64url_decode(blob_b64)
    except Exception as exc:  # noqa: BLE001 - any decode failure is a decrypt failure.
        raise RPIError("decrypt_failed") from exc
    return open_sealed(blob, recipient_priv, aad=aad)
