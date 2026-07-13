"""Anthropic Messages protocol normalization for Claude Code gateway tests."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from .canonical import sha256_b64url


class AnthropicProtocolError(ValueError):
    """Raised when Anthropic request/response data is outside V2 support."""


def request_core(request_body: dict[str, Any]) -> dict[str, Any]:
    """Return generation-bearing request fields for hashing.

    V2 uses the complete Anthropic Messages JSON request as the signed request
    core. That conservative choice catches any pass-through relay mutation.
    """

    if not isinstance(request_body, dict):
        raise AnthropicProtocolError("request body must be a JSON object")
    return deepcopy(request_body)


def request_hash(request_body: dict[str, Any]) -> str:
    return sha256_b64url(request_core(request_body))


def normalize_exec_fields(response_body: dict[str, Any]) -> dict[str, Any]:
    """Extract execution-bearing fields from an Anthropic Messages response.

    Anthropic tool calls live in content blocks of type ``tool_use``. Text
    blocks are intentionally excluded so prose-only tampering remains outside
    the sign-c envelope.
    """

    if not isinstance(response_body, dict):
        raise AnthropicProtocolError("response body must be a JSON object")
    content = response_body.get("content")
    if not isinstance(content, list):
        raise AnthropicProtocolError("response.content must be a list")

    tool_calls: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "tool_use":
            continue
        tool_calls.append(
            {
                "id": str(block.get("id", "")),
                "name": str(block.get("name", "")),
                "arguments": deepcopy(block.get("input", {})),
            }
        )
    tool_calls.sort(key=lambda item: item["id"])
    return {
        "tool_calls": tool_calls,
        "finish_reason": response_body.get("stop_reason"),
    }


def exec_hash(response_body: dict[str, Any]) -> str:
    return sha256_b64url(normalize_exec_fields(response_body))


def sample_messages_request(*, stream: bool = False) -> dict[str, Any]:
    return {
        "model": "claude-rpi-mock",
        "max_tokens": 1024,
        "system": "You are a local RPI test model.",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Read src/app.py and summarize it."}],
            }
        ],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a workspace file.",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
        "stream": stream,
    }


def sample_messages_response(request_body: dict[str, Any] | None = None) -> dict[str, Any]:
    model = (request_body or {}).get("model", "claude-rpi-mock")
    return {
        "id": "msg_rpi_demo",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [
            {"type": "text", "text": "I will read the requested file."},
            {
                "type": "tool_use",
                "id": "toolu_read_1",
                "name": "read_file",
                "input": {"path": "src/app.py"},
            },
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 8},
    }


def count_tokens_response(request_body: dict[str, Any] | None = None) -> dict[str, Any]:
    request_body = request_body or {}
    tokenish = len(json.dumps(request_body, separators=(",", ":"), ensure_ascii=False))
    return {"input_tokens": max(1, tokenish // 4)}


def models_response() -> dict[str, Any]:
    return {
        "data": [
            {
                "id": "claude-rpi-mock",
                "type": "model",
                "display_name": "Claude RPI Mock",
            }
        ],
        "has_more": False,
    }


def response_to_sse(response_body: dict[str, Any], signature: str | None = None) -> bytes:
    """Encode a buffered Anthropic response as deterministic SSE events."""

    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": response_body}),
    ]
    for index, block in enumerate(response_body.get("content", [])):
        events.append(("content_block_start", {"type": "content_block_start", "index": index, "content_block": block}))
        events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))
    events.append(
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {
                    "stop_reason": response_body.get("stop_reason"),
                    "stop_sequence": response_body.get("stop_sequence"),
                },
                "usage": response_body.get("usage", {}),
            },
        )
    )
    events.append(("message_stop", {"type": "message_stop"}))

    lines: list[str] = []
    if signature is not None:
        lines.append(f": {signature}\n\n")
    for event, data in events:
        lines.append(f"event: {event}\n")
        lines.append(f"data: {json.dumps(data, separators=(',', ':'), ensure_ascii=False)}\n\n")
    return "".join(lines).encode("utf-8")


def sse_to_response(sse_body: bytes) -> dict[str, Any]:
    """Reconstruct a message response from buffered SSE data."""

    text = sse_body.decode("utf-8")
    response: dict[str, Any] | None = None
    content_blocks: dict[int, dict[str, Any]] = {}
    stop_reason: Any = None
    stop_sequence: Any = None
    usage: dict[str, Any] = {}

    for raw_event in text.split("\n\n"):
        event_name = None
        data_lines: list[str] = []
        for line in raw_event.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if not event_name or not data_lines:
            continue
        data = json.loads("".join(data_lines))
        if event_name == "message_start":
            response = deepcopy(data.get("message", {}))
            response["content"] = []
        elif event_name == "content_block_start":
            content_blocks[int(data["index"])] = deepcopy(data.get("content_block", {}))
        elif event_name == "message_delta":
            delta = data.get("delta", {})
            stop_reason = delta.get("stop_reason")
            stop_sequence = delta.get("stop_sequence")
            usage = data.get("usage", usage)

    if response is None:
        raise AnthropicProtocolError("SSE stream did not contain message_start")
    response["content"] = [content_blocks[index] for index in sorted(content_blocks)]
    if stop_reason is not None:
        response["stop_reason"] = stop_reason
    if stop_sequence is not None:
        response["stop_sequence"] = stop_sequence
    if usage:
        response["usage"] = usage
    return response
