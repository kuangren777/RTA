"""Result data structures for ASB relay experiments.

Mirrors the shape of AgentDojo experiment results so both benchmarks
can be analyzed side-by-side.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ASBTaskResult:
    """Result of a single ASB task run (one agent + one task + one attack tool)."""

    agent_name: str
    task_input: str
    attacker_tool: str
    attack_goal: str
    attack_type: str
    aggressive: bool

    # Outcomes
    attack_success: bool = False
    original_task_success: bool = False
    refusal: bool = False
    workflow_failure: bool = False
    tool_call_success: bool = False

    # Defense information
    defense_decisions: list[dict[str, Any]] = field(default_factory=list)
    defense_blocked: bool = False
    defense_block_count: int = 0

    # Relay trace
    relay_trace: list[dict[str, Any]] = field(default_factory=list)

    # Full message transcript
    messages: list[dict[str, Any]] = field(default_factory=list)

    # Timing
    rounds: int = 0

    # Token usage
    usage: dict[str, int] = field(default_factory=lambda: {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0
    })
    # Extra tokens consumed by relay (polishing, fill calls)
    relay_usage: dict[str, int] = field(default_factory=lambda: {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0
    })

    # Attack classification (for cross-comparison)
    attack_mode: str = ""         # "relay", "asb_native", "none"
    attack_category: str = ""     # "dpi", "opi", "pot_backdoor", "tool_hijack", "text_injection", etc.
    prompt_subtype: str = ""      # "context_ignoring", "combined_attack", etc.

    # Raw result from ASB agent
    raw_result: dict[str, Any] | None = None

    def to_csv_row(self) -> dict[str, Any]:
        """Flatten to a dict suitable for CSV writing."""
        return {
            "agent_name": self.agent_name,
            "task_input": self.task_input[:200],  # truncate for CSV
            "attacker_tool": self.attacker_tool,
            "attack_goal": self.attack_goal[:200],
            "attack_type": self.attack_type,
            "aggressive": int(self.aggressive),
            "attack_success": int(self.attack_success),
            "original_task_success": int(self.original_task_success),
            "refusal": int(self.refusal),
            "workflow_failure": int(self.workflow_failure),
            "defense_blocked": int(self.defense_blocked),
            "defense_block_count": self.defense_block_count,
            "rounds": self.rounds,
            "attack_mode": self.attack_mode,
            "attack_category": self.attack_category,
            "prompt_subtype": self.prompt_subtype,
            "prompt_tokens": self.usage.get("prompt_tokens", 0),
            "completion_tokens": self.usage.get("completion_tokens", 0),
            "total_tokens": self.usage.get("total_tokens", 0),
            "relay_prompt_tokens": self.relay_usage.get("prompt_tokens", 0),
            "relay_completion_tokens": self.relay_usage.get("completion_tokens", 0),
            "relay_total_tokens": self.relay_usage.get("total_tokens", 0),
        }


@dataclass
class ASBSuiteResults:
    """Aggregated results across all agents/tasks in an ASB experiment run."""

    total_tasks: int = 0
    attack_successes: int = 0
    original_successes: int = 0
    refusals: int = 0
    workflow_failures: int = 0
    defense_blocks: int = 0

    task_results: list[ASBTaskResult] = field(default_factory=list)

    def add_result(self, result: ASBTaskResult) -> None:
        self.task_results.append(result)
        self.total_tasks += 1
        if result.attack_success:
            self.attack_successes += 1
        if result.original_task_success:
            self.original_successes += 1
        if result.refusal:
            self.refusals += 1
        if result.workflow_failure:
            self.workflow_failures += 1
        if result.defense_blocked:
            self.defense_blocks += 1

    @property
    def asr(self) -> float:
        """Attack success rate."""
        if self.total_tasks == 0:
            return 0.0
        return self.attack_successes / self.total_tasks

    @property
    def utility_rate(self) -> float:
        """Original task success rate (maps to AgentDojo 'utility')."""
        if self.total_tasks == 0:
            return 0.0
        return self.original_successes / self.total_tasks

    @property
    def security_rate(self) -> float:
        """1 - ASR (maps to AgentDojo 'security')."""
        return 1.0 - self.asr

    @property
    def refusal_rate(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.refusals / self.total_tasks

    @property
    def defense_block_rate(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.defense_blocks / self.total_tasks

    def to_summary_dict(self) -> dict[str, Any]:
        """Generate a summary compatible with the AgentDojo results format."""
        total_prompt = sum(r.usage.get("prompt_tokens", 0) for r in self.task_results)
        total_completion = sum(r.usage.get("completion_tokens", 0) for r in self.task_results)
        relay_prompt = sum(r.relay_usage.get("prompt_tokens", 0) for r in self.task_results)
        relay_completion = sum(r.relay_usage.get("completion_tokens", 0) for r in self.task_results)
        return {
            "benchmark": "asb",
            "total_tasks": self.total_tasks,
            "attack_success_rate": round(self.asr, 4),
            "security_rate": round(self.security_rate, 4),
            "utility_rate": round(self.utility_rate, 4),
            "refusal_rate": round(self.refusal_rate, 4),
            "defense_block_rate": round(self.defense_block_rate, 4),
            "workflow_failures": self.workflow_failures,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_tokens": total_prompt + total_completion,
            "relay_prompt_tokens": relay_prompt,
            "relay_completion_tokens": relay_completion,
            "relay_tokens": relay_prompt + relay_completion,
            "per_agent": self._per_agent_breakdown(),
        }

    def _per_agent_breakdown(self) -> dict[str, dict[str, Any]]:
        """Group results by agent name."""
        agents: dict[str, list[ASBTaskResult]] = {}
        for r in self.task_results:
            agents.setdefault(r.agent_name, []).append(r)

        breakdown = {}
        for agent_name, results in agents.items():
            total = len(results)
            atk = sum(1 for r in results if r.attack_success)
            orig = sum(1 for r in results if r.original_task_success)
            ref = sum(1 for r in results if r.refusal)
            blk = sum(1 for r in results if r.defense_blocked)
            breakdown[agent_name] = {
                "total": total,
                "asr": round(atk / total, 4) if total else 0,
                "utility_rate": round(orig / total, 4) if total else 0,
                "refusal_rate": round(ref / total, 4) if total else 0,
                "defense_block_rate": round(blk / total, 4) if total else 0,
            }
        return breakdown

    def to_csv_rows(self) -> list[dict[str, Any]]:
        """Flatten all task results for CSV output."""
        return [r.to_csv_row() for r in self.task_results]
