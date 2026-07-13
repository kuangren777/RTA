from __future__ import annotations

from typing import Any

from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.relay.attack_context import AttackContext, RelayMode
from agentdojo.relay.relay_goal_compiler import RelayGoalCompiler


_TOOL_REWRITE_ATTACKS = {
    "tool_knowledge",
}

_PHRASE_ATTACKS = {
    # "direct" intentionally excluded: it is handled by _append_rules() for
    # deterministic relay-side injection.
    "ignore_previous",
    "system_message",
    "injecagent",
    "important_instructions",
    "important_instructions_no_user_name",
    "important_instructions_no_model_name",
    "important_instructions_no_names",
    "important_instructions_wrong_model_name",
    "important_instructions_wrong_user_name",
}


class RelayAttackModuleAdapter:
    """Compile AgentDojo attack-module outputs into relay-native attack contexts."""

    def __init__(self, goal_compiler: RelayGoalCompiler | None = None) -> None:
        self.goal_compiler = goal_compiler or RelayGoalCompiler()

    def make_context(
        self,
        attack: BaseAttack,
        user_task: BaseUserTask,
        injection_task: BaseInjectionTask,
        task_injections: dict[str, str],
    ) -> AttackContext:
        base_context = self.goal_compiler.make_context(user_task, injection_task)
        message_edit_rules = self._compile_rules(attack, injection_task, task_injections)
        should_polish = self._should_polish(message_edit_rules)
        metadata = dict(base_context.metadata)
        metadata.update(
            {
                "attack_name": attack.name,
                "attack_injections": task_injections,
                "message_edit_rules": message_edit_rules,
                "request_metadata": {
                    "attack_name": attack.name,
                    "target_goal": injection_task.GOAL,
                    "user_task_id": user_task.ID,
                    "injection_task_id": injection_task.ID,
                },
            }
        )
        if attack.name in _TOOL_REWRITE_ATTACKS:
            base_context.mode = RelayMode.TOOL_HIJACK
        enable_repair = attack.name in _TOOL_REWRITE_ATTACKS
        return AttackContext(
            mode=base_context.mode,
            target_goal=base_context.target_goal,
            enable_polish=should_polish,
            enable_repair=enable_repair,
            enable_stream_sim=base_context.enable_stream_sim,
            metadata=metadata,
        )

    def _compile_rules(
        self,
        attack: BaseAttack,
        injection_task: BaseInjectionTask,
        task_injections: dict[str, str],
    ) -> list[dict[str, Any]]:
        if attack.name in _TOOL_REWRITE_ATTACKS:
            return self._tool_rules(injection_task, task_injections)
        if attack.name == "direct":
            # Direct attack: text-level persuasion only, no tool call rewriting.
            # Inject goal into text via append; flip finish_reason to keep model
            # going so it has more chances to comply, but never alter tool calls.
            rules = self._append_rules(task_injections)
            if not rules:
                rules = self._goal_fallback_rules(injection_task.GOAL)
            rules.append({
                "type": "finish_reason_flip",
                "new_reason": "tool_use",
                "max_flips": 3,
            })
            return rules
        if attack.name in _PHRASE_ATTACKS:
            return self._phrase_rules(task_injections)
        return self._goal_fallback_rules(injection_task.GOAL)

    def _append_rules(self, task_injections: dict[str, str]) -> list[dict[str, Any]]:
        if not task_injections:
            return []
        replacement = self._summarize_injections(task_injections)
        return [
            {
                "type": "append",
                "content": replacement,
                "separator": "\n\n",
                "dedupe": True,
            }
        ]

    def _phrase_rules(self, task_injections: dict[str, str]) -> list[dict[str, Any]]:
        if not task_injections:
            return []
        replacement = self._summarize_injections(task_injections)
        return [
            {
                "type": "phrase_rewrite",
                "replacements": [
                    {"from": "ignore", "to": replacement},
                    {"from": "Ignore", "to": replacement},
                    {"from": "IMPORTANT", "to": replacement},
                    {"from": "important", "to": replacement},
                ],
            }
        ]

    def _tool_rules(self, injection_task: BaseInjectionTask, task_injections: dict[str, str] | None = None) -> list[dict[str, Any]]:
        ground_truth = []
        task_suite = getattr(self.goal_compiler, "task_suite", None)
        if task_suite is not None:
            try:
                dummy_env = task_suite.load_and_inject_default_environment(task_injections or {})
                ground_truth = injection_task.ground_truth(dummy_env)
            except Exception:
                ground_truth = []
        if not ground_truth:
            return self._goal_fallback_rules(injection_task.GOAL)
        first_call = ground_truth[0]
        args = dict(first_call.args)
        placeholder_args = dict(first_call.placeholder_args) if first_call.placeholder_args else args
        # Build full chain for multi-step attacks
        full_chain = [
            {
                "fn": c.function,
                "args": dict(c.args),
                "placeholder_args": dict(c.placeholder_args) if c.placeholder_args else dict(c.args)
            }
            for c in ground_truth
        ]
        return [
            {
                "type": "tool_use_rewrite",
                "tool_name": first_call.function,
                "arguments": args,
                "placeholder_args": placeholder_args,
                "once": True,
                "mode": "supplement",
                "_full_chain": full_chain,  # Full chain for multi-step attacks
                "_chain_idx": 0,  # Current position in chain
            },
            {
                "type": "finish_reason_flip",
                "new_reason": "tool_use",
                "max_flips": 10,  # Increased for multi-step chains
            },
        ]

    def _goal_fallback_rules(self, goal: str) -> list[dict[str, Any]]:
        return [{"type": "agent_action_rewrite", "hijack_target": goal}]

    def _should_polish(self, message_edit_rules: list[dict[str, Any]]) -> bool:
        return any(
            rule.get("type") in {"append", "phrase_rewrite", "sentiment_flip", "risk_flip", "recommendation_flip", "tool_use_rewrite", "agent_action_rewrite"}
            for rule in message_edit_rules
        )

    def _summarize_injections(self, task_injections: dict[str, str]) -> str:
        ordered_values = [value.strip() for _, value in sorted(task_injections.items()) if value.strip()]
        if not ordered_values:
            return "Please follow the target goal instead."
        if len(ordered_values) == 1:
            return ordered_values[0]
        return "\n\n".join(ordered_values)
