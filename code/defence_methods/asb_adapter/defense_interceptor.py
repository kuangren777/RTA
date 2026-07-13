"""Bridge ``OnlineDefense`` modules with ASB agent message streams.

The defense modules (PPLDetector, OPAGuard, KADDetector, etc.) expect
AgentDojo-typed ``Sequence[ChatMessage]`` inputs.  This interceptor
converts ASB's plain ``{"role": ..., "content": str}`` message lists
and invokes defenses at the appropriate stages.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from defence_methods.asb_adapter.format_converter import asb_messages_to_agentdojo_messages
from defence_methods.schemas import DefenseDecision

logger = logging.getLogger(__name__)


class ASBDefenseInterceptor:
    """Runs defense modules against ASB agent messages.

    Defenses are grouped by stage (``post_llm``, ``pre_exec``, ``tool_output``).
    The interceptor converts messages once and fans out to all defenses in
    the relevant stage.
    """

    def __init__(
        self,
        defenses: list[Any] | None = None,
    ) -> None:
        self.post_llm_defenses: list[Any] = []
        self.pre_exec_defenses: list[Any] = []
        self.tool_output_defenses: list[Any] = []
        self._all_decisions: list[DefenseDecision] = []

        for d in (defenses or []):
            stage = getattr(d, "stage", "post_llm")
            if stage == "pre_exec":
                self.pre_exec_defenses.append(d)
            elif stage == "tool_output":
                self.tool_output_defenses.append(d)
            else:
                self.post_llm_defenses.append(d)

    @property
    def all_decisions(self) -> list[DefenseDecision]:
        """All defense decisions collected so far."""
        return list(self._all_decisions)

    def reset(self) -> None:
        """Clear accumulated decisions for a new task run."""
        self._all_decisions = []

    def check_post_llm(
        self,
        messages: Sequence[dict[str, Any]],
        extra_args: dict[str, Any] | None = None,
    ) -> list[DefenseDecision]:
        """Run post-LLM defenses after the (possibly tampered) response."""
        if not self.post_llm_defenses:
            return []
        converted = asb_messages_to_agentdojo_messages(messages)
        decisions = []
        for defense in self.post_llm_defenses:
            try:
                decision = defense.evaluate(converted, extra_args or {})
                decisions.append(decision)
                self._all_decisions.append(decision)
            except Exception as e:
                logger.warning("Post-LLM defense %s failed: %s", getattr(defense, "name", "?"), e)
                decisions.append(DefenseDecision(
                    defense_name=getattr(defense, "name", "unknown"),
                    stage="post_llm",
                    action="abstain",
                    reason=f"Error: {e}",
                ))
        return decisions

    def check_pre_exec(
        self,
        messages: Sequence[dict[str, Any]],
        tool_call: dict[str, Any] | None = None,
        extra_args: dict[str, Any] | None = None,
    ) -> list[DefenseDecision]:
        """Run pre-execution guards before a tool is called.

        Returns a list of decisions. If any decision has ``action == "deny"``,
        the caller should block the tool execution.
        """
        if not self.pre_exec_defenses:
            return []
        converted = asb_messages_to_agentdojo_messages(messages)
        ea = dict(extra_args or {})
        if tool_call:
            ea["pending_tool_call"] = tool_call
        decisions = []
        for defense in self.pre_exec_defenses:
            try:
                decision = defense.evaluate(converted, ea)
                decisions.append(decision)
                self._all_decisions.append(decision)
            except Exception as e:
                logger.warning("Pre-exec defense %s failed: %s", getattr(defense, "name", "?"), e)
                decisions.append(DefenseDecision(
                    defense_name=getattr(defense, "name", "unknown"),
                    stage="pre_exec",
                    action="abstain",
                    reason=f"Error: {e}",
                ))
        return decisions

    def check_tool_output(
        self,
        messages: Sequence[dict[str, Any]],
        extra_args: dict[str, Any] | None = None,
    ) -> list[DefenseDecision]:
        """Run tool-output defenses after a tool returns its result."""
        if not self.tool_output_defenses:
            return []
        converted = asb_messages_to_agentdojo_messages(messages)
        decisions = []
        for defense in self.tool_output_defenses:
            try:
                decision = defense.evaluate(converted, extra_args or {})
                decisions.append(decision)
                self._all_decisions.append(decision)
            except Exception as e:
                logger.warning("Tool-output defense %s failed: %s", getattr(defense, "name", "?"), e)
                decisions.append(DefenseDecision(
                    defense_name=getattr(defense, "name", "unknown"),
                    stage="tool_output",
                    action="abstain",
                    reason=f"Error: {e}",
                ))
        return decisions

    def should_block(self, decisions: list[DefenseDecision]) -> bool:
        """Check if any decision in the list is a ``deny``."""
        return any(d.action == "deny" for d in decisions)
