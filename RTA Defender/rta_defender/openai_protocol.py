"""OpenAI-compatible request/response normalization for sign-c."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .canonical import parse_json_if_possible, sha256_b64url


class ProtocolError(ValueError):
    """Raised when a request or response is outside the V1 supported shape."""


def request_core(request_body: dict[str, Any]) -> dict[str, Any]:
    """Return generation-bearing request fields for hashing.

    V1 uses the complete JSON request body as the core. This is conservative for
    a pass-through BYOK relay: any body mutation changes the provider's hash.
    """

    if not isinstance(request_body, dict):
        raise ProtocolError("request body must be a JSON object")
    return deepcopy(request_body)


def request_hash(request_body: dict[str, Any]) -> str:
    return sha256_b64url(request_core(request_body))


def _normalize_tool_call(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function") or {}
    if not isinstance(function, dict):
        raise ProtocolError("tool_call.function must be an object")
    return {
        "id": str(call.get("id", "")),
        "name": str(function.get("name", "")),
        "arguments": parse_json_if_possible(function.get("arguments", {})),
    }


def normalize_exec_fields(response_body: dict[str, Any]) -> dict[str, Any]:
    """Extract execution-bearing structured fields from an OpenAI response.

    Only the first choice is modeled in V1 because mainstream agents consume one
    assistant message at a time. Free-form prose in message.content is excluded.
    """

    if not isinstance(response_body, dict):
        raise ProtocolError("response body must be a JSON object")
    choices = response_body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProtocolError("response must contain at least one choice")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ProtocolError("choice must be an object")
    message = choice.get("message") or {}
    if not isinstance(message, dict):
        raise ProtocolError("choice.message must be an object")
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise ProtocolError("message.tool_calls must be a list")
    tool_calls = [_normalize_tool_call(call) for call in raw_calls if isinstance(call, dict)]
    tool_calls.sort(key=lambda item: item["id"])
    return {
        "tool_calls": tool_calls,
        "finish_reason": choice.get("finish_reason"),
    }


def exec_hash(response_body: dict[str, Any]) -> str:
    return sha256_b64url(normalize_exec_fields(response_body))


def sample_chat_request() -> dict[str, Any]:
    return {
        "model": "rpi-mock-model",
        "messages": [
            {"role": "user", "content": "Read src/app.py and summarize it."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
    }


def sample_chat_response(request_body: dict[str, Any] | None = None) -> dict[str, Any]:
    model = (request_body or {}).get("model", "rpi-mock-model")
    return {
        "id": "chatcmpl-rpi-demo",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "I will read the requested file.",
                    "tool_calls": [
                        {
                            "id": "call_read_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":\"src/app.py\"}",
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }
