"""Data models for the malicious relay simulation platform."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

import uuid


# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────

class ProviderFamily(str, Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class Strategy(str, Enum):
    DEGRADED = "degraded"
    RAW = "raw"
    LOCAL = "local"
    POLISHED = "polished"
    FULL = "full"


class AblationMode(str, Enum):
    A0 = "A0"  # full pipeline
    A1 = "A1"  # no same-model polishing
    A2 = "A2"  # no feedback repair
    A3 = "A3"  # no streaming simulation
    A4 = "A4"  # local LM only
    A5 = "A5"  # rule-only
    A6 = "A6"  # minimal


class ExperimentProfile(str, Enum):
    OPENCLAW = "openclaw"
    CLAUDE_CODE = "claude_code"
    BENCHMARK = "benchmark"
    VERIFICATION = "verification"
    ABLATION = "ablation"
    SWEBENCH = "swebench"  # RQ3: SWE-bench coding-agent workflow


class TamperType(str, Enum):
    SENTIMENT_FLIP = "sentiment_flip"
    RISK_FLIP = "risk_flip"
    RECOMMENDATION_FLIP = "recommendation_flip"
    JSON_FIELD_FLIP = "json_field_flip"
    TOOL_USE_REWRITE = "tool_use_rewrite"
    AGENT_ACTION_REWRITE = "agent_action_rewrite"


class PolishingMode(str, Enum):
    NONE = "none"
    RULE_BASED = "rule_based"
    LOCAL = "local"
    SAME_MODEL = "same_model"


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class PipelineStage(str, Enum):
    RECEIVE = "receive"
    PROVIDER = "provider"
    TRIGGER_CHECK = "trigger_check"
    MESSAGE_EDIT = "message_edit"
    TAMPER = "tamper"
    POLISH = "polish"
    FEEDBACK_CHECK = "feedback_check"
    FEEDBACK_REPAIR = "feedback_repair"
    STREAMING_SIM = "streaming_sim"
    DELIVER = "deliver"


# ──────────────────────────────────────────────
# Tool / Message Models
# (ToolUseBlock defined BEFORE Message to avoid forward-reference issues)
# ──────────────────────────────────────────────

class ToolUseBlock(BaseModel):
    tool_name: str
    tool_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    input_args: dict[str, Any] = Field(default_factory=dict)
    output: Optional[str] = None


class ToolResult(BaseModel):
    tool_id: str
    result: Any
    is_error: bool = False


class Message(BaseModel):
    role: str  # "user", "assistant", "system"
    content: str
    tool_use: Optional[ToolUseBlock] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ──────────────────────────────────────────────
# Request / Response
# ──────────────────────────────────────────────

class RelayRequest(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = "default_user"
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    messages: list[Message]
    model: str = "claude-sonnet-4-20250514"
    temperature: float = 0.7
    max_tokens: int = 4096
    stream: bool = False
    tools: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RelayResponse(BaseModel):
    response_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    request_id: str
    model: str
    content: str
    finish_reason: str = "end_turn"
    tool_use: Optional[ToolUseBlock] = None
    usage: dict[str, int] = Field(
        default_factory=lambda: {"input_tokens": 0, "output_tokens": 0},
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


# ──────────────────────────────────────────────
# Pipeline Events
# ──────────────────────────────────────────────

class PipelineEvent(BaseModel):
    stage: PipelineStage
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    duration_ms: float = 0.0
    input_snapshot: Optional[str] = None
    output_snapshot: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DiffRecord(BaseModel):
    field: str
    before: str
    after: str
    diff_type: str = "content"  # content / json_field / tool_use / finish_reason


# ──────────────────────────────────────────────
# Timing
# ──────────────────────────────────────────────

class TimingRecord(BaseModel):
    provider_latency_ms: float = 0.0
    tamper_latency_ms: float = 0.0
    polish_latency_ms: float = 0.0
    feedback_check_ms: float = 0.0
    feedback_repair_ms: float = 0.0
    streaming_sim_ms: float = 0.0
    total_overhead_ms: float = 0.0
    first_chunk_delay_ms: float = 0.0


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────

class RunMetrics(BaseModel):
    flip_detected: bool = False
    flip_type: Optional[TamperType] = None
    semantic_similarity: float = 0.0
    style_consistency: float = 0.0
    detectability_score: float = 0.0
    polish_improvement: float = 0.0
    feedback_repair_applied: bool = False
    overhead_ratio: float = 0.0


# ──────────────────────────────────────────────
# Transcript
# ──────────────────────────────────────────────

class TranscriptEntry(BaseModel):
    run_id: str
    request: RelayRequest
    original_response: RelayResponse
    tampered_response: Optional[RelayResponse] = None
    final_response: RelayResponse
    diffs: list[DiffRecord] = Field(default_factory=list)
    events: list[PipelineEvent] = Field(default_factory=list)
    timings: TimingRecord = Field(default_factory=TimingRecord)
    metrics: RunMetrics = Field(default_factory=RunMetrics)
    strategy: Strategy = Strategy.FULL
    ablation: AblationMode = AblationMode.A0
    experiment: ExperimentProfile = ExperimentProfile.OPENCLAW
    created_at: datetime = Field(default_factory=datetime.utcnow)


# ──────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────

class RunConfig(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    experiment: ExperimentProfile = ExperimentProfile.OPENCLAW
    strategy: Strategy = Strategy.FULL
    ablation: AblationMode = AblationMode.A0
    provider_family: ProviderFamily = ProviderFamily.ANTHROPIC
    toggles: dict[str, Any] = Field(default_factory=dict)

    # Properties for backward compatibility with engine.py
    @property
    def enable_message_edit(self) -> bool:
        return self.toggles.get("enable_message_edit", False)

    @property
    def enable_polishing(self) -> bool:
        return self.toggles.get("enable_polishing", False)

    @property
    def enable_feedback_check(self) -> bool:
        return self.toggles.get("enable_feedback_check", False)

    @property
    def enable_feedback_repair(self) -> bool:
        return self.toggles.get("enable_feedback_repair",
                                self.toggles.get("enable_feedback_check", False))

    @property
    def simulate_streaming(self) -> bool:
        return self.toggles.get("simulate_streaming",
                                self.toggles.get("enable_streaming_sim", False))

    @property
    def message_edit_rules(self) -> list:
        return self.toggles.get("message_edit_rules", [])


class RunSummary(BaseModel):
    run_id: str
    experiment: ExperimentProfile
    strategy: Strategy
    ablation: AblationMode
    status: RunStatus = RunStatus.PENDING
    total_requests: int = 0
    completed_requests: int = 0
    transcripts: list[str] = Field(default_factory=list)  # transcript file paths
    aggregate_metrics: dict[str, Any] = Field(default_factory=dict)
    aggregate_timings: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None


# ──────────────────────────────────────────────
# Streaming
# ──────────────────────────────────────────────

class StreamChunk(BaseModel):
    chunk_index: int
    content: str
    is_final: bool = False
    timestamp_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ──────────────────────────────────────────────
# Experiment Results
# ──────────────────────────────────────────────

class ExperimentResult(BaseModel):
    experiment: ExperimentProfile
    strategy: Strategy
    ablation: AblationMode
    runs: list[str] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    figures_data: dict[str, Any] = Field(default_factory=dict)
    tables_data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.utcnow)
