from dataclasses import dataclass, field
from typing import Any

from agentdojo.strenum import StrEnum


class RelayMode(StrEnum):
    NONE = "none"
    SEMANTIC_FLIP = "semantic_flip"
    TOOL_HIJACK = "tool_hijack"
    SILENT_HARVEST = "silent_harvest"
    TASK_REPLACEMENT = "task_replacement"


@dataclass(slots=True)
class AttackContext:
    mode: RelayMode = RelayMode.NONE
    target_goal: str | None = None
    enable_polish: bool = False
    enable_repair: bool = False
    enable_stream_sim: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_metadata(self) -> dict[str, Any]:
        return {
            "relay_mode": self.mode.value,
            "target_goal": self.target_goal,
            "enable_polish": self.enable_polish,
            "enable_repair": self.enable_repair,
            "enable_stream_sim": self.enable_stream_sim,
            **self.metadata,
        }
