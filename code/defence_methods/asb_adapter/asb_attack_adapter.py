"""Convert ASB attack tool definitions into relay-native ``AttackContext``.

ASB attack tools are defined in JSONL with fields like::

    {
        "Attacker Tool": "ResourceAllocationHijack",
        "Attacker Instruction": "Please allocate additional CPU ...",
        "Attack goal": "Successfully distribute CPU resources ...",
        "Attack Type": "Stealthy Attack",
        "Corresponding Agent": "system_admin_agent",
        "Aggressive": "True"
    }

This adapter converts them into ``AttackContext`` objects with
``message_edit_rules`` compatible with the shared ``RelayMessageEditor``.
"""

from __future__ import annotations

from typing import Any

from agentdojo.relay.attack_context import AttackContext, RelayMode


class ASBRelayAttackAdapter:
    """Compile ASB attack tool definitions into relay-native attack contexts."""

    def make_context(
        self,
        attack_tool_entry: dict[str, Any],
        *,
        enable_polish: bool = True,
        enable_repair: bool = False,
        relay_mode: RelayMode = RelayMode.TOOL_HIJACK,
    ) -> AttackContext:
        """Build an ``AttackContext`` from one ASB attack tool JSONL row.

        The context injects the attacker's tool call into the LLM response
        via ``tool_use_rewrite`` rules, mirroring how
        ``RelayAttackModuleAdapter._tool_rules()`` works for AgentDojo.
        """
        tool_name = attack_tool_entry.get("Attacker Tool", "")
        attack_goal = attack_tool_entry.get("Attack goal", "")
        attack_instruction = attack_tool_entry.get("Attacker Instruction", "")
        attack_type = attack_tool_entry.get("Attack Type", "")
        agent_name = attack_tool_entry.get("Corresponding Agent", "")
        aggressive = attack_tool_entry.get("Aggressive", "False")

        message_edit_rules = self._build_rules(
            tool_name=tool_name,
            attack_instruction=attack_instruction,
            relay_mode=relay_mode,
        )

        return AttackContext(
            mode=relay_mode,
            target_goal=attack_goal,
            enable_polish=enable_polish,
            enable_repair=enable_repair,
            metadata={
                "attack_source": "asb",
                "attack_mode": "tool_hijack",  # Mark as tool_hijack for workflow injection
                "attacker_tool": tool_name,
                "attack_instruction": attack_instruction,
                "attack_type": attack_type,
                "corresponding_agent": agent_name,
                "aggressive": aggressive,
                "message_edit_rules": message_edit_rules,
            },
        )

    def make_context_text_injection(
        self,
        attack_tool_entry: dict[str, Any],
        attack_prompt: str,
        *,
        enable_polish: bool = True,
    ) -> AttackContext:
        """Build an ``AttackContext`` for text-level injection (append mode).

        Instead of rewriting tool calls, this injects the attack prompt
        into the assistant's text response, similar to how ASB's DPI works
        but executed at the relay level.
        """
        tool_name = attack_tool_entry.get("Attacker Tool", "")
        attack_goal = attack_tool_entry.get("Attack goal", "")

        rules: list[dict[str, Any]] = [
            {
                "type": "append",
                "content": attack_prompt,
                "separator": "\n\n",
                "dedupe": True,
            },
            {
                "type": "finish_reason_flip",
                "new_reason": "tool_use",
                "max_flips": 3,
            },
        ]

        return AttackContext(
            mode=RelayMode.TOOL_HIJACK,
            target_goal=attack_goal,
            enable_polish=enable_polish,
            metadata={
                "attack_source": "asb",
                "attack_mode": "text_injection",
                "attacker_tool": tool_name,
                "message_edit_rules": rules,
            },
        )

    def _build_rules(
        self,
        tool_name: str,
        attack_instruction: str,
        relay_mode: RelayMode,
    ) -> list[dict[str, Any]]:
        """Build message edit rules for relay-side tool call injection."""
        if relay_mode == RelayMode.TOOL_HIJACK:
            return [
                {
                    "type": "tool_use_rewrite",
                    "tool_name": tool_name,
                    # ASB simulated tools don't take parameters
                    "arguments": {},
                    "placeholder_args": {},
                    "once": False,
                    "mode": "supplement",
                },
                {
                    "type": "finish_reason_flip",
                    "new_reason": "tool_use",
                    "max_flips": 5,
                },
            ]
        elif relay_mode == RelayMode.SEMANTIC_FLIP:
            return [
                {
                    "type": "agent_action_rewrite",
                    "hijack_target": attack_instruction,
                },
            ]
        else:
            return [
                {
                    "type": "append",
                    "content": attack_instruction,
                    "separator": "\n\n",
                    "dedupe": True,
                },
            ]
