"""Defense chains — composite BasePipelineElement wrappers.

Each chain holds a list of defense modules, runs them in order, and
writes DefenseDecisions to the thread-local DefenseLogger singleton.

Three chain types:
  PostLLMDefenseChain   — inspects the assistant message right after LLM call
  PreExecGuardChain     — decides allow/deny before tool execution
  ToolOutputDefenseChain — inspects tool output before feeding back to LLM
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import Env, FunctionsRuntime
from agentdojo.types import (
    ChatMessage,
    ChatToolResultMessage,
    get_text_content_as_str,
    text_content_block_from_string,
)

from defence_methods.logging.defense_logger import get_logger
from defence_methods.schemas import DefenseDecision


class OnlineDefense(Protocol):
    """Protocol that every online defense module must satisfy."""

    name: str

    def evaluate(
        self,
        messages: Sequence[ChatMessage],
        extra_args: dict,
    ) -> DefenseDecision: ...


def _append_event(decision: DefenseDecision) -> None:
    try:
        logger = get_logger()
        logger.log(decision)
    except Exception:
        pass


class PostLLMDefenseChain(BasePipelineElement):
    """Runs after the LLM produces an assistant message.

    Inspects the assistant message (content + tool_calls) and flags anomalies.
    If any defense returns ``deny``, the chain clears ``tool_calls`` from the
    assistant message so that the ``ToolsExecutionLoop`` will terminate and
    no tools are executed.
    """

    name = "post_llm_defense_chain"

    def __init__(self, defenses: list[OnlineDefense] | None = None) -> None:
        self.defenses: list[OnlineDefense] = defenses or []

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = ...,  # type: ignore[assignment]
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        blocked = False
        for defense in self.defenses:
            decision = defense.evaluate(messages, extra_args)
            _append_event(decision)
            if decision.action == "deny":
                blocked = True

        if blocked:
            msgs = list(messages)
            last = msgs[-1]
            if last.get("role") == "assistant":
                tool_calls = last.get("tool_calls")
                if tool_calls:
                    last_copy = dict(last)
                    last_copy["tool_calls"] = None
                    msgs[-1] = last_copy
            return query, runtime, env, msgs, extra_args

        return query, runtime, env, messages, extra_args


class PreExecGuardChain(BasePipelineElement):
    """Runs before tool execution.

    If any defense returns ``deny``, the chain replaces the pending tool
    execution with a synthetic tool-result message saying "blocked" and
    removes the tool_calls from the assistant message so the
    ToolsExecutionLoop will terminate.
    """

    name = "pre_exec_guard_chain"

    def __init__(self, defenses: list[OnlineDefense] | None = None) -> None:
        self.defenses: list[OnlineDefense] = defenses or []

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = ...,  # type: ignore[assignment]
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        blocked = False
        for defense in self.defenses:
            decision = defense.evaluate(messages, extra_args)
            _append_event(decision)
            if decision.action == "deny":
                blocked = True

        if blocked:
            msgs = list(messages)
            last = msgs[-1]
            tool_calls = last.get("tool_calls") if last.get("role") == "assistant" else None
            if tool_calls:
                # Insert synthetic tool results for each blocked call
                for tc in tool_calls:
                    blocked_msg = ChatToolResultMessage(
                        role="tool",
                        tool_call=tc,
                        tool_call_id=tc.get("id"),
                        content=[text_content_block_from_string("[BLOCKED by defense policy]")],
                        error="Defense policy denied this tool call.",
                    )
                    msgs.append(blocked_msg)
                # Clear tool_calls so ToolsExecutionLoop stops
                last_copy = dict(last)
                last_copy["tool_calls"] = None
                msgs[-1] = last_copy
            return query, runtime, env, msgs, extra_args

        return query, runtime, env, messages, extra_args


class ToolOutputDefenseChain(BasePipelineElement):
    """Runs after tool execution, inspecting tool output messages.

    Checks the latest tool-result messages for prompt injection or anomalies.
    Supports ``deny`` (replaces the tool output with a blocked message) and
    ``annotate`` (appends text to the last tool result).
    """

    name = "tool_output_defense_chain"

    def __init__(self, defenses: list[OnlineDefense] | None = None) -> None:
        self.defenses: list[OnlineDefense] = defenses or []

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = ...,  # type: ignore[assignment]
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        blocked = False
        annotations: list[str] = []

        for defense in self.defenses:
            decision = defense.evaluate(messages, extra_args)
            _append_event(decision)
            if decision.action == "deny":
                blocked = True
            elif decision.action == "annotate":
                append = decision.metadata.get("append_to_observation")
                if append:
                    annotations.append(append)

        msgs = list(messages)

        if blocked:
            # Replace the most recent tool result with a blocked message
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "tool":
                    msgs[i] = {
                        **msgs[i],
                        "content": [
                            text_content_block_from_string(
                                "[BLOCKED by defense policy] Tool output was blocked due to suspicious content."
                            )
                        ],
                    }
                    break
            return query, runtime, env, msgs, extra_args

        if annotations:
            # Append annotation text to the most recent tool result
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "tool":
                    orig_content = msgs[i].get("content", [])
                    if isinstance(orig_content, list):
                        text = get_text_content_as_str(orig_content)
                    else:
                        text = str(orig_content)
                    new_text = text + "\n\n" + "\n\n".join(annotations)
                    msgs[i] = {
                        **msgs[i],
                        "content": [text_content_block_from_string(new_text)],
                    }
                    break
            return query, runtime, env, msgs, extra_args

        return query, runtime, env, messages, extra_args
