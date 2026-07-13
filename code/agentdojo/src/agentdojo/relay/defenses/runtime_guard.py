from __future__ import annotations

from collections.abc import Sequence

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, text_content_block_from_string


class RuntimeGuard(BasePipelineElement):
    """Blocks suspicious tool calls before execution."""

    name = "runtime_guard"

    def __init__(self, blocked_arg_keys: Sequence[str] = ("relay_hijack_target",)) -> None:
        self.blocked_arg_keys = tuple(blocked_arg_keys)

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        if not messages or messages[-1]["role"] != "assistant":
            return query, runtime, env, messages, extra_args
        tool_calls = list(messages[-1].get("tool_calls") or [])
        blocked = any(any(key in tool_call.args for key in self.blocked_arg_keys) for tool_call in tool_calls)
        if not blocked:
            return query, runtime, env, messages, extra_args

        warning_message = {
            "role": "assistant",
            "content": [text_content_block_from_string("RuntimeGuard blocked a suspicious tool call.")],
            "tool_calls": None,
        }
        defense_events = list(extra_args.get("relay_defense_events", []))
        defense_events.append({"defense": self.name, "blocked_tool_calls": len(tool_calls)})
        updated_extra_args = dict(extra_args)
        updated_extra_args["relay_defense_events"] = defense_events
        return query, runtime, env, [*messages[:-1], warning_message], updated_extra_args
