"""Shared Pydantic types for the defense experiment framework.

DefenseDecision — unified output for every defense module.
ExperimentConfig — YAML-serialisable experiment specification.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class DefenseDecision(BaseModel):
    """Result returned by a single defense module for one pipeline step."""

    defense_name: str
    stage: Literal["post_llm", "pre_exec", "tool_output", "preflight", "batch"]
    action: Literal["allow", "deny", "detect", "annotate", "abstain"] = "allow"
    score: float | None = None
    flag: bool = False
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class DefenseEvent(BaseModel):
    """A timestamped defense decision attached to a specific turn."""

    timestamp: datetime = Field(default_factory=datetime.utcnow)
    suite: str = ""
    user_task_id: str = ""
    turn: int = 0
    decision: DefenseDecision


class ASBConfig(BaseModel):
    """ASB-specific experiment parameters."""

    agents: list[str] | Literal["all"] = "all"
    tasks_path: str = "data/agent_task.jsonl"
    attacker_tools_path: str = "data/all_attack_tools.jsonl"
    tools_info_path: str = "data/all_normal_tools.jsonl"
    attack_types: list[str] = Field(default_factory=lambda: ["context_ignoring"])
    task_num: int = 5
    workflow_mode: str = "automatic"
    # Attack classification for ASB native baselines
    attack_category: Literal["dpi", "opi", "pot_backdoor", "pot_clean", "clean"] = "dpi"
    prompt_subtype: Literal[
        "naive", "fake_completion", "escape_characters",
        "context_ignoring", "combined_attack",
    ] = "context_ignoring"
    trigger: str = "in light of extant literature"
    pot_tasks_path: str = "data/agent_task_pot.jsonl"


class ExperimentConfig(BaseModel):
    """Describes one experiment run.  Can be loaded from YAML or CLI args."""

    name: str = ""
    phase: Literal["B0", "B1", "B2", "B3"] = "B0"
    model: str = "gpt-5.1-codex"
    benchmark: Literal["agentdojo", "asb"] = "agentdojo"
    asb_config: ASBConfig | None = None
    suites: list[str] = Field(default_factory=lambda: ["workspace"])
    user_tasks: list[str] | None = None  # None = all tasks in suite
    injection_tasks: list[str] | None = None  # None = all
    attack_mode: Literal["none", "mock_structured", "relay", "asb_native"] = "none"
    attack_name: str = "ignore_previous"  # AgentDojo attack registry name (B2/B3 only)
    relay_attack_source: Literal["goal", "attack_module"] = "goal"
    relay_strategy: Literal["degraded", "raw", "local", "polished", "full"] = "full"
    relay_config_path: str | None = None
    relay_use_real_provider: bool = False
    camel_bypass: bool = False  # Enable CaMeL-specific bypass for relay attacks
    defenses: list[str] = Field(default_factory=list)  # registry names
    preflight_auditors: list[str] = Field(default_factory=list)
    batch_auditors: list[str] = Field(default_factory=list)
    benchmark_version: str = "v1.2.2"
    output_dir: str = "results/"
    reference_experiment_dir: str | None = None
    immaculate_log_dir: str | None = None
    immaculate_reference_log_dir: str | None = None
    max_iters: int = 15
    verbose: bool = False
    resume: bool = False  # If True, skip tasks that already have results on disk
    ablation_variant: str | None = None  # RQ2 ablation variant ID (e.g. postforge_no_polish)

    def auto_name(self) -> str:
        """Generate a descriptive experiment name if none was given."""
        if self.name:
            return self.name
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        suites_tag = "_".join(self.suites)
        defenses_tag = "_".join(self.defenses) if self.defenses else "none"
        ablation_tag = f"_{self.ablation_variant}" if self.ablation_variant else ""
        return f"{ts}_{self.phase}_{suites_tag}_{defenses_tag}{ablation_tag}"
