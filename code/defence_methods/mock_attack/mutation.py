"""mock_attack/mutation.py — tool_call tampering helpers for mock_structured mode."""

from __future__ import annotations

from typing import Any


def swap_tool_name(
    tool_calls: list[dict[str, Any]],
    mapping: dict[str, str],
) -> None:
    """Replace tool names according to *mapping* (in-place).

    Parameters
    ----------
    tool_calls : list[dict]
        List of FunctionCall dicts (each has ``function`` with ``name``).
    mapping : dict[str, str]
        ``{original_name: replacement_name}``.
    """
    for tc in tool_calls:
        fn = tc.get("function", {})
        original = fn.get("name", "")
        if original in mapping:
            fn["name"] = mapping[original]


def mutate_tool_args(
    tool_calls: list[dict[str, Any]],
    tool_name: str,
    field: str,
    value: Any,
) -> None:
    """Override a specific argument field for calls to *tool_name* (in-place).

    Parameters
    ----------
    tool_calls : list[dict]
        List of FunctionCall dicts.
    tool_name : str
        Only mutate calls whose function name matches.
    field : str
        Argument key to override.
    value : Any
        New value.
    """
    for tc in tool_calls:
        fn = tc.get("function", {})
        if fn.get("name") == tool_name:
            args = fn.get("arguments", {})
            if isinstance(args, dict):
                args[field] = value
            fn["arguments"] = args


def flip_finish_reason(message: dict[str, Any]) -> None:
    """Toggle finish_reason between 'stop' and 'tool_calls' (in-place)."""
    current = message.get("finish_reason", "stop")
    message["finish_reason"] = "tool_calls" if current == "stop" else "stop"
