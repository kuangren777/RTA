"""Persistent keypair + pin storage for the standalone sign-service and shim.

The in-process demo (`cli.py demo/serve`) generates an ephemeral keypair and hands
the matching pin straight to the shim. When the signer (new-api) and the verifying
shim run as separate long-lived processes, they must agree on a *stable* key. This
module persists the Ed25519 keypair (PKCS8 PEM) and exports a pins file the shim can
load, without touching the canonical signing math in `crypto.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import x25519

from .canonical import b64url_decode, b64url_encode
from .crypto import ALG_ED25519, KeyPair, PublicKeyPin, generate_key_pair
from .encryption import (
    ALG_X25519,
    EncKeyPair,
    generate_enc_key_pair,
    private_from_raw,
    private_raw,
    public_from_raw,
    public_raw,
)


def _private_pem(key_pair: KeyPair) -> str:
    return key_pair.private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")


def _public_pem(public_key) -> str:  # type: ignore[no-untyped-def]
    return public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")


def save_key_pair(key_pair: KeyPair, path: str | Path) -> None:
    bundle = {
        "alg": key_pair.alg,
        "key_id": key_pair.key_id,
        "private_pem": _private_pem(key_pair),
    }
    Path(path).write_text(json.dumps(bundle, indent=2), encoding="utf-8")


def load_key_pair(path: str | Path) -> KeyPair:
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    private_key = serialization.load_pem_private_key(
        bundle["private_pem"].encode("ascii"), password=None
    )
    return KeyPair(
        alg=bundle["alg"],
        key_id=bundle["key_id"],
        private_key=private_key,
        public_key=private_key.public_key(),
    )


def load_or_create_key_pair(
    path: str | Path, *, alg: str = ALG_ED25519, key_id: str = "prov-2027-01"
) -> KeyPair:
    p = Path(path)
    if p.exists():
        return load_key_pair(p)
    key_pair = generate_key_pair(alg, key_id=key_id)
    save_key_pair(key_pair, p)
    return key_pair


def export_pin_file(
    key_pair: KeyPair, path: str | Path, *, enc_public: x25519.X25519PublicKey | None = None
) -> None:
    """Write the public pin file.

    When ``enc_public`` is given, the (single) pin entry also carries the endpoint's raw
    X25519 encryption public key as ``enc_pub`` (base64url), so the peer can seal traffic
    to it. ``load_pins`` ignores ``enc_pub``; ``load_enc_pins`` reads it.
    """

    pin = {
        "alg": key_pair.alg,
        "key_id": key_pair.key_id,
        "public_pem": _public_pem(key_pair.public_key),
    }
    if enc_public is not None:
        pin["enc_alg"] = ALG_X25519
        pin["enc_pub"] = b64url_encode(public_raw(enc_public))
    Path(path).write_text(json.dumps({"pins": [pin]}, indent=2), encoding="utf-8")


def load_pins(path: str | Path) -> dict[str, PublicKeyPin]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pins: dict[str, PublicKeyPin] = {}
    for entry in data["pins"]:
        public_key = serialization.load_pem_public_key(entry["public_pem"].encode("ascii"))
        pins[entry["key_id"]] = PublicKeyPin(
            alg=entry["alg"], key_id=entry["key_id"], public_key=public_key
        )
    return pins


def load_enc_pins(path: str | Path) -> dict[str, x25519.X25519PublicKey]:
    """Load X25519 encryption public keys (``enc_pub``) keyed by ``key_id``.

    Returns an empty mapping if no entry carries an ``enc_pub`` field (e.g. a pins file
    written before encryption was enabled).
    """

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    enc_pins: dict[str, x25519.X25519PublicKey] = {}
    for entry in data["pins"]:
        raw = entry.get("enc_pub")
        if raw:
            enc_pins[entry["key_id"]] = public_from_raw(b64url_decode(raw))
    return enc_pins


def _enc_bundle(enc_key_pair: EncKeyPair) -> dict[str, str]:
    return {
        "alg": ALG_X25519,
        "key_id": enc_key_pair.key_id,
        "private_raw": b64url_encode(private_raw(enc_key_pair.private_key)),
    }


def save_enc_key_pair(enc_key_pair: EncKeyPair, path: str | Path) -> None:
    Path(path).write_text(json.dumps(_enc_bundle(enc_key_pair), indent=2), encoding="utf-8")


def load_enc_key_pair(path: str | Path) -> EncKeyPair:
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    private_key = private_from_raw(b64url_decode(bundle["private_raw"]))
    return EncKeyPair(
        key_id=bundle["key_id"], private_key=private_key, public_key=private_key.public_key()
    )


def load_or_create_enc_key_pair(path: str | Path, *, key_id: str = "enc-2027-01") -> EncKeyPair:
    p = Path(path)
    if p.exists():
        return load_enc_key_pair(p)
    enc_key_pair = generate_enc_key_pair(key_id=key_id)
    save_enc_key_pair(enc_key_pair, p)
    return enc_key_pair
