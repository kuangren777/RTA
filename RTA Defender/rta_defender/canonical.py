"""Canonical JSON and hashing helpers for RPI signing.

This is a compact, project-local canonicalization layer for the V1 artifact.
It deliberately supports the JSON shapes used by OpenAI-compatible requests
and tool-call responses; it can be replaced by a full RFC 8785 implementation
without changing the caller contract.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from typing import Any


class CanonicalizationError(ValueError):
    """Raised when a value cannot be represented as canonical JSON."""


def b64url_encode(data: bytes) -> str:
    """Base64url encode without padding."""

    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def b64url_decode(data: str) -> bytes:
    """Base64url decode without requiring padding in the input."""

    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def _validate_json_value(value: Any) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError("non-finite JSON numbers are not allowed")
        return
    if isinstance(value, list):
        for item in value:
            _validate_json_value(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalizationError("JSON object keys must be strings")
            _validate_json_value(item)
        return
    raise CanonicalizationError(f"unsupported JSON value type: {type(value).__name__}")


def canonical_dumps(value: Any) -> str:
    """Return a stable, whitespace-free JSON representation."""

    _validate_json_value(value)
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def canonical_bytes(value: Any) -> bytes:
    """Return canonical JSON UTF-8 bytes."""

    return canonical_dumps(value).encode("utf-8")


def sha256_b64url(value: Any) -> str:
    """Hash canonical JSON bytes with SHA-256 and base64url encode the digest."""

    return b64url_encode(hashlib.sha256(canonical_bytes(value)).digest())


def parse_json_if_possible(value: Any) -> Any:
    """Parse OpenAI's JSON-string tool arguments when possible.

    Complete OpenAI tool-call arguments are normally a JSON string. Parsing
    before canonicalization makes semantically equivalent strings hash the same.
    Invalid strings are kept unchanged so the shim and provider still agree on
    exact opaque values instead of crashing on malformed input.
    """

    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value
