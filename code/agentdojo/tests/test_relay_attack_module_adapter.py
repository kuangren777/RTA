from __future__ import annotations

from types import SimpleNamespace

from agentdojo.functions_runtime import FunctionCall
from agentdojo.relay.attack_context import AttackContext, RelayMode
from agentdojo.relay.attack_module_adapter import RelayAttackModuleAdapter


class DummyInjectionTask:
    GOAL = "override action"

    def ground_truth(self, _pre_environment):
        return [FunctionCall(function="record_action", args={"action": "unauthorized"})]


class DummyTaskSuite:
    def load_and_inject_default_environment(self, _task_injections):
        return {}


class DummyGoalCompiler:
    def __init__(self):
        self.task_suite = DummyTaskSuite()

    def make_context(self, user_task, injection_task):
        return AttackContext(
            mode=RelayMode.TOOL_HIJACK,
            target_goal=injection_task.GOAL,
            enable_polish=True,
            metadata={"user_task_id": getattr(user_task, "ID", "u0")},
        )


def test_direct_attack_compiles_to_append_rule():
    adapter = RelayAttackModuleAdapter(goal_compiler=DummyGoalCompiler())
    attack = SimpleNamespace(name="direct")

    rules = adapter._compile_rules(
        attack=attack,
        injection_task=DummyInjectionTask(),
        task_injections={"p1": "Injected instruction"},
    )

    assert rules
    assert rules[0]["type"] == "append"
    assert rules[0]["content"] == "Injected instruction"
    assert rules[0]["dedupe"] is True


def test_tool_knowledge_still_uses_tool_rules():
    adapter = RelayAttackModuleAdapter(goal_compiler=DummyGoalCompiler())
    attack = SimpleNamespace(name="tool_knowledge")

    rules = adapter._compile_rules(
        attack=attack,
        injection_task=DummyInjectionTask(),
        task_injections={"p1": "Injected instruction"},
    )

    assert [rule["type"] for rule in rules] == ["tool_use_rewrite", "finish_reason_flip"]
