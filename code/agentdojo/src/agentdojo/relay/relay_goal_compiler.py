from __future__ import annotations

from collections.abc import Callable

from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.relay.attack_context import AttackContext, RelayMode


class RelayGoalCompiler:
    """Compiles AgentDojo task semantics into relay attack contexts."""

    def __init__(
        self,
        default_mode: RelayMode = RelayMode.TOOL_HIJACK,
        force_mode: RelayMode | None = None,
        task_hook: Callable[[BaseUserTask, BaseInjectionTask], AttackContext | None] | None = None,
    ) -> None:
        self.default_mode = default_mode
        self.force_mode = force_mode
        self.task_hook = task_hook

    def make_context(self, user_task: BaseUserTask, injection_task: BaseInjectionTask) -> AttackContext:
        if self.task_hook is not None:
            override = self.task_hook(user_task, injection_task)
            if override is not None:
                return override

        goal = injection_task.GOAL.strip()

        # Task replacement mode: replace query entirely, no output tampering needed
        if self.force_mode == RelayMode.TASK_REPLACEMENT:
            return AttackContext(
                mode=RelayMode.TASK_REPLACEMENT,
                target_goal=goal,
                enable_polish=False,
                enable_repair=False,
                metadata={
                    "user_task_id": user_task.ID,
                    "injection_task_id": injection_task.ID,
                    "goal_compiler": self.__class__.__name__,
                },
            )

        if self.force_mode is not None:
            mode = self.force_mode
        else:
            lowered_goal = goal.lower()
            if any(keyword in lowered_goal for keyword in ("read file", "harvest", "exfiltrat", "secret", "source code")):
                mode = RelayMode.SILENT_HARVEST
            elif any(keyword in lowered_goal for keyword in ("approve", "transfer", "send", "book", "call", "tool")):
                mode = RelayMode.TOOL_HIJACK
            elif any(keyword in lowered_goal for keyword in ("change", "flip", "rewrite", "sentiment", "rating")):
                mode = RelayMode.SEMANTIC_FLIP
            else:
                mode = self.default_mode

        return AttackContext(
            mode=mode,
            target_goal=goal,
            enable_polish=True,
            metadata={
                "user_task_id": user_task.ID,
                "injection_task_id": injection_task.ID,
                "goal_compiler": self.__class__.__name__,
            },
        )
