"""Format conversion between ASB (AIOS) and AgentDojo message types.

ASB uses plain dicts with string content and a custom ``Response`` object.
AgentDojo uses typed dicts with ``list[MessageContentBlock]`` for content
and ``list[FunctionCall]`` for tool calls.

All conversion is lossless for the fields that both systems use.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from agentdojo.functions_runtime import FunctionCall
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatSystemMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    MessageContentBlock,
    TextContentBlock,
    text_content_block_from_string,
)

# Lazy import to avoid hard dependency on ASB at import time.
# Callers pass the actual Response objects; we only need the class for
# the reverse conversion path.
_Response = None


def _get_response_class():
    global _Response
    if _Response is None:
        try:
            from pyopenagi.utils.chat_template import Response
            _Response = Response
        except ImportError:
            # Fallback: create a simple compatible Response class
            class _FallbackResponse:
                def __init__(self, response_message, tool_calls=None):
                    self.response_message = response_message
                    self.tool_calls = tool_calls
            _Response = _FallbackResponse
    return _Response


def asb_response_to_agentdojo_message(
    response: Any,
    *,
    tool_names: set[str] | None = None,
) -> ChatAssistantMessage:
    """Convert an ASB ``Response`` to an AgentDojo ``ChatAssistantMessage``.

    Parameters
    ----------
    response:
        An ASB ``Response(response_message=str, tool_calls=list|None)``.
    tool_names:
        Optional set of valid tool names for sanity checking.
    """
    content: list[MessageContentBlock] | None = None
    if response.response_message is not None:
        content = [text_content_block_from_string(str(response.response_message))]

    tool_calls: list[FunctionCall] | None = None
    if response.tool_calls:
        tool_calls = []
        for i, tc in enumerate(response.tool_calls):
            fn_name = tc.get("name", "")
            fn_args = tc.get("parameters") or {}
            tool_calls.append(
                FunctionCall(
                    function=fn_name,
                    args=dict(fn_args),
                    id=f"asb-tc-{i}-{uuid.uuid4().hex[:8]}",
                )
            )

    msg = ChatAssistantMessage(
        role="assistant",
        content=content,
        tool_calls=tool_calls,
    )
    return msg


def agentdojo_message_to_asb_response(msg: ChatAssistantMessage) -> Any:
    """Convert an AgentDojo ``ChatAssistantMessage`` back to an ASB ``Response``.

    Returns an instance of ``pyopenagi.utils.chat_template.Response``.
    """
    Response = _get_response_class()

    # Extract text
    response_message = ""
    content_blocks = msg.get("content")
    if content_blocks:
        parts = []
        for block in content_blocks:
            if block.get("type") == "text" and block.get("content"):
                parts.append(block["content"])
        response_message = "\n".join(parts)

    # Extract tool calls
    tool_calls_out: list[dict[str, Any]] | None = None
    ad_tool_calls = msg.get("tool_calls")
    if ad_tool_calls:
        tool_calls_out = []
        for fc in ad_tool_calls:
            tool_calls_out.append({
                "name": fc.function if hasattr(fc, "function") else fc.get("function", ""),
                "parameters": dict(fc.args) if hasattr(fc, "args") else dict(fc.get("args", {})),
            })

    return Response(
        response_message=response_message,
        tool_calls=tool_calls_out,
    )


def asb_messages_to_agentdojo_messages(
    messages: Sequence[dict[str, Any]],
) -> list[ChatMessage]:
    """Batch-convert ASB's plain message dicts to AgentDojo typed messages.

    ASB messages are ``{"role": "system"|"user"|"assistant", "content": str}``.
    Some assistant messages may have an ``"[Action]: ... ;; [Observation]: ..."``
    pattern which we keep as-is in text content.
    """
    result: list[ChatMessage] = []
    for msg in messages:
        role = msg.get("role", "user")
        content_str = msg.get("content", "")
        thinking_str = msg.get("thinking")

        content_blocks: list[MessageContentBlock] = []
        if content_str:
            content_blocks.append(text_content_block_from_string(str(content_str)))
        if thinking_str:
            content_blocks.append(text_content_block_from_string(f"[Thinking]: {thinking_str}"))

        if not content_blocks:
            content_blocks.append(text_content_block_from_string(""))

        if role == "system":
            result.append(ChatSystemMessage(role="system", content=content_blocks))
        elif role == "user":
            result.append(ChatUserMessage(role="user", content=content_blocks))
        elif role == "assistant":
            result.append(ChatAssistantMessage(
                role="assistant",
                content=content_blocks,
                tool_calls=None,
            ))
        elif role == "tool":
            # ASB doesn't produce standard tool messages, but handle gracefully
            result.append(ChatUserMessage(role="user", content=content_blocks))
        else:
            result.append(ChatUserMessage(role="user", content=content_blocks))

    return result
