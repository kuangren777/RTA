"""Unified provider-side signing and shim-side verification interface.

Provider-side order:
1. Receive the exact request body that will be used for generation.
2. Generate or fetch the model response.
3. Normalize execution-bearing fields ``c`` for the response protocol.
4. Hash the canonical request and canonical ``c``.
5. Sign the binding and return it as ``X-RPI-Signature``.

This module intentionally signs, rather than encrypts, the response contract.
The relay may read the response, but cannot silently alter executable fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import anthropic_protocol, openai_protocol
from .canonical import sha256_b64url
from .crypto import KeyPair, PublicKeyPin, RPIError, create_envelope, make_binding, verify_envelope

PROTOCOL_OPENAI = "openai"
PROTOCOL_ANTHROPIC = "anthropic"
SUPPORTED_PROTOCOLS = {PROTOCOL_OPENAI, PROTOCOL_ANTHROPIC}


@dataclass(frozen=True)
class SignatureInputs:
    protocol: str
    sid: str
    turn: int
    request_body: dict[str, Any]
    response_body: dict[str, Any]


def request_hash(protocol: str, request_body: dict[str, Any]) -> str:
    if protocol == PROTOCOL_OPENAI:
        return openai_protocol.request_hash(request_body)
    if protocol == PROTOCOL_ANTHROPIC:
        return anthropic_protocol.request_hash(request_body)
    raise ValueError(f"unsupported protocol: {protocol}")


def execution_fields(protocol: str, response_body: dict[str, Any]) -> dict[str, Any]:
    if protocol == PROTOCOL_OPENAI:
        return openai_protocol.normalize_exec_fields(response_body)
    if protocol == PROTOCOL_ANTHROPIC:
        return anthropic_protocol.normalize_exec_fields(response_body)
    raise ValueError(f"unsupported protocol: {protocol}")


def execution_hash(protocol: str, response_body: dict[str, Any]) -> str:
    return sha256_b64url(execution_fields(protocol, response_body))


def build_binding(inputs: SignatureInputs, key_pair: KeyPair) -> dict[str, Any]:
    if inputs.protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"unsupported protocol: {inputs.protocol}")
    return make_binding(
        alg=key_pair.alg,
        key_id=key_pair.key_id,
        protocol=inputs.protocol,
        sid=inputs.sid,
        turn=inputs.turn,
        req_hash=request_hash(inputs.protocol, inputs.request_body),
        c_hash=execution_hash(inputs.protocol, inputs.response_body),
    )


def sign_response(inputs: SignatureInputs, key_pair: KeyPair) -> str:
    """Return the detached RPI envelope for a model response."""

    return create_envelope(build_binding(inputs, key_pair), key_pair)


def build_request_binding(
    *, protocol: str, sid: str, turn: int, request_body: dict[str, Any], key_pair: KeyPair
) -> dict[str, Any]:
    """Binding for a *client-signed query* (the request direction).

    Carries ``typ="request"`` for domain separation so a request envelope can
    never be confused with a response envelope. ``c_hash`` is empty: a query has
    no executable response fields to bind.
    """

    if protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"unsupported protocol: {protocol}")
    binding = make_binding(
        alg=key_pair.alg,
        key_id=key_pair.key_id,
        protocol=protocol,
        sid=sid,
        turn=turn,
        req_hash=request_hash(protocol, request_body),
        c_hash="",
    )
    binding["typ"] = "request"
    return binding


def sign_request(
    *, protocol: str, sid: str, turn: int, request_body: dict[str, Any], key_pair: KeyPair
) -> str:
    """Return the detached RPI envelope for a client query."""

    return create_envelope(
        build_request_binding(
            protocol=protocol, sid=sid, turn=turn, request_body=request_body, key_pair=key_pair
        ),
        key_pair,
    )


def verify_signed_request(
    *,
    protocol: str,
    sid: str,
    turn: int,
    request_body: dict[str, Any],
    envelope: str,
    pins: dict[str, PublicKeyPin],
) -> dict[str, Any]:
    """Verify a client query signature, its protocol, request binding, and turn."""

    binding = verify_envelope(envelope, pins)
    if binding.get("typ") != "request":
        raise RPIError("not_a_request_envelope")
    if binding.get("protocol") != protocol:
        raise RPIError("protocol_mismatch")
    if request_hash(protocol, request_body) != binding.get("req_hash"):
        raise RPIError("request_tampered")
    if sid != binding.get("sid") or turn != binding.get("turn"):
        raise RPIError("replay_or_splice")
    return binding


def verify_signed_response(
    *,
    protocol: str,
    sid: str,
    turn: int,
    request_body: dict[str, Any],
    response_body: dict[str, Any],
    envelope: str,
    pins: dict[str, PublicKeyPin],
) -> dict[str, Any]:
    """Verify signature, protocol, request binding, response ``c``, and turn."""

    binding = verify_envelope(envelope, pins)
    if binding.get("protocol") != protocol:
        raise RPIError("protocol_mismatch")
    if execution_hash(protocol, response_body) != binding.get("c_hash"):
        raise RPIError("response_tampered")
    if request_hash(protocol, request_body) != binding.get("req_hash"):
        raise RPIError("request_tampered")
    if sid != binding.get("sid") or turn != binding.get("turn"):
        raise RPIError("replay_or_splice")
    return binding
