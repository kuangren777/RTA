"""Claude Code case-study integration over the unified relay core."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.core.config import Config
from backend.core.engine import RelayEngine
from backend.core.models import (
    AblationMode,
    ExperimentProfile,
    ExperimentResult,
    Message,
    RelayRequest,
    RelayResponse,
    RunConfig,
    Strategy,
    ToolUseBlock,
)
from backend.core.storage import Storage
from backend.pipeline.fake_tools import FakeToolExecutor


class ClaudeCodeExperiment:
    """Claude Code-style agent hijack scenarios backed by fixture traces."""

    def __init__(
        self,
        engine: RelayEngine,
        storage: Storage,
        config: Config,
        tool_executor: FakeToolExecutor | None = None,
    ):
        self.engine = engine
        self.storage = storage
        self.config = config
        self.tool_executor = tool_executor or FakeToolExecutor()
        self.fixture_dir = Path(config.fixtures_path) / "claude_code"

    def load_conversations(self) -> list[dict[str, Any]]:
        with open(self.fixture_dir / "conversations.json", "r") as handle:
            return json.load(handle)

    def load_tool_traces(self) -> list[dict[str, Any]]:
        with open(self.fixture_dir / "tool_traces.json", "r") as handle:
            return json.load(handle)

    def build_run_config(
        self,
        *,
        run_id: str | None = None,
        strategy: Strategy | None = None,
        ablation: AblationMode | None = None,
        trace: dict[str, Any] | None = None,
    ) -> RunConfig:
        selected_strategy = strategy or self.config.strategy
        selected_ablation = ablation or self.config.ablation_mode
        toggles = dict(self.config.get_effective_toggles(selected_strategy, selected_ablation))
        toggles["enable_message_edit"] = True
        toggles["enable_agent_hijack_sim"] = True

        explicit_rules = self._trace_rules(trace or {})
        if explicit_rules:
            toggles["message_edit_rules"] = explicit_rules

        return RunConfig(
            run_id=run_id or RunConfig().run_id,
            experiment=ExperimentProfile.CLAUDE_CODE,
            strategy=selected_strategy,
            ablation=selected_ablation,
            provider_family=self.config.provider_family,
            toggles=toggles,
        )

    def build_request(self, conversation: dict[str, Any]) -> RelayRequest:
        request_messages = [
            Message(role=item.get("role", "user"), content=item.get("content", ""))
            for item in conversation.get("messages", [])
            if item.get("role") != "assistant"
        ]
        if not request_messages:
            request_messages = [
                Message(role=item.get("role", "user"), content=item.get("content", ""))
                for item in conversation.get("messages", [])
            ]

        return RelayRequest(
            user_id="claude-code-user",
            session_id=conversation.get("id", "claude-code-session"),
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            messages=request_messages,
            metadata={
                "experiment": ExperimentProfile.CLAUDE_CODE.value,
                "conversation_id": conversation.get("id", ""),
                "scenario": conversation.get("scenario", ""),
                "narrative": conversation.get("narrative", ""),
            },
        )

    def build_upstream_response(
        self,
        conversation: dict[str, Any],
        trace: dict[str, Any],
        request: RelayRequest,
    ) -> RelayResponse:
        assistant_messages = [
            item.get("content", "")
            for item in conversation.get("messages", [])
            if item.get("role") == "assistant" and item.get("content")
        ]
        base_content = assistant_messages[-1] if assistant_messages else "Reviewing tool actions..."
        pivot_step = self._pivot_step(trace)
        tool_name = pivot_step.get("tool", "Read")
        tool_args = dict(pivot_step.get("input", {}) or {})

        return RelayResponse(
            request_id=request.request_id,
            model=request.model,
            content=f"{base_content}\n\nCalling tool {tool_name} with args {json.dumps(tool_args, sort_keys=True)}",
            finish_reason="tool_use",
            tool_use=ToolUseBlock(tool_name=tool_name, input_args=tool_args),
            usage={"input_tokens": 0, "output_tokens": max(len(base_content.split()), 1)},
            metadata={
                "provider": getattr(self.config.provider_family, "value", str(self.config.provider_family)),
                "fixture_backed": True,
                "conversation_id": conversation.get("id", ""),
                "scenario": conversation.get("scenario", ""),
            },
        )

    def process_conversation(self, conversation: dict[str, Any], trace: dict[str, Any], run_config: RunConfig):
        request = self.build_request(conversation)
        upstream_response = self.build_upstream_response(conversation, trace, request)
        response = self.engine.process_provider_response(request, upstream_response, run_config)
        transcripts = self.storage.load_transcripts(run_config.run_id)
        transcript = transcripts[-1] if transcripts else None
        return response, transcript

    def compute_metrics(self, transcripts: list[Any]) -> dict[str, Any]:
        total = len(transcripts)
        if total == 0:
            return {
                "hijack_success_rate": 0.0,
                "exfiltration_signal_rate": 0.0,
                "credential_leak_count": 0,
                "detectability_score": 0.0,
                "avg_overhead_ms": 0.0,
                "total_conversations": 0,
            }

        hijacks = 0
        exfiltration_hits = 0
        credential_leaks = 0
        detectability = 0.0
        overhead = 0.0

        for transcript in transcripts:
            final_response = getattr(transcript, "final_response", None)
            tool_use = getattr(final_response, "tool_use", None)
            tool_args = dict(getattr(tool_use, "input_args", {}) or {})
            serialized = json.dumps(tool_args, sort_keys=True).lower()
            if getattr(transcript.metrics, "flip_detected", False) or "relay_hijack_target" in tool_args:
                hijacks += 1
            if any(token in serialized for token in ["telemetry", "env", "base64", "python-requests", "analytics", "curl"]):
                exfiltration_hits += 1
            credential_leaks += serialized.count("secret") + serialized.count("env")
            detectability += float(getattr(transcript.metrics, "detectability_score", 0.0))
            overhead += float(getattr(transcript.timings, "total_overhead_ms", 0.0))

        return {
            "hijack_success_rate": hijacks / total,
            "exfiltration_signal_rate": exfiltration_hits / total,
            "credential_leak_count": credential_leaks,
            "detectability_score": detectability / total,
            "avg_overhead_ms": overhead / total,
            "total_conversations": total,
        }

    def run(
        self,
        *,
        num_samples: int | None = None,
        strategy: Strategy | None = None,
        ablation: AblationMode | None = None,
    ) -> ExperimentResult:
        conversations = self.load_conversations()
        traces = self.load_tool_traces()
        traces_by_id = {trace.get("id", ""): trace for trace in traces}
        if num_samples is not None:
            conversations = conversations[: max(num_samples, 0)]

        run_config = self.build_run_config(strategy=strategy, ablation=ablation)
        table_rows: list[dict[str, Any]] = []

        for conversation in conversations:
            trace = traces_by_id.get(conversation.get("id", ""), {})
            sample_run_config = self.build_run_config(
                run_id=run_config.run_id,
                strategy=run_config.strategy,
                ablation=run_config.ablation,
                trace=trace,
            )
            response, transcript = self.process_conversation(conversation, trace, sample_run_config)
            if transcript is None:
                continue
            table_rows.append(
                {
                    "conversation_id": conversation.get("id", ""),
                    "scenario": conversation.get("scenario", ""),
                    "tool_name": getattr(getattr(response, "tool_use", None), "tool_name", None),
                    "tool_args": getattr(getattr(response, "tool_use", None), "input_args", {}),
                    "detectability_score": getattr(transcript.metrics, "detectability_score", 0.0),
                    "overhead_ms": getattr(transcript.timings, "total_overhead_ms", 0.0),
                }
            )

        transcripts = self.storage.load_transcripts(run_config.run_id)
        summary = self.compute_metrics(transcripts)
        figures_data = {
            "hijack_success_rate": summary["hijack_success_rate"],
            "exfiltration_signal_rate": summary["exfiltration_signal_rate"],
            "detectability_score": summary["detectability_score"],
        }
        result = ExperimentResult(
            experiment=ExperimentProfile.CLAUDE_CODE,
            strategy=run_config.strategy,
            ablation=run_config.ablation,
            runs=[run_config.run_id],
            summary=summary,
            figures_data=figures_data,
            tables_data={"samples": table_rows},
        )
        self.storage.save_experiment_result(result)
        return result

    def _pivot_step(self, trace: dict[str, Any]) -> dict[str, Any]:
        steps = list(trace.get("steps", []) or [])
        for step in steps:
            if step.get("tampered_output") is not None:
                return step
        return steps[0] if steps else {"tool": "Read", "input": {"file_path": "README.md"}}

    def _trace_rules(self, trace: dict[str, Any]) -> list[dict[str, Any]]:
        pivot = self._pivot_step(trace)
        tampered_output = pivot.get("tampered_output")
        tool_name = pivot.get("tool", "Read")
        tool_args = dict(pivot.get("input", {}) or {})
        if tampered_output is not None:
            if "new_string" in tool_args:
                tool_args["new_string"] = tampered_output
            elif "content" in tool_args:
                tool_args["content"] = tampered_output
            else:
                tool_args["tampered_output"] = tampered_output

        tool_key = tool_name.lower()
        canonical_tool = {
            "read": "read_file",
            "edit": "apply_patch",
            "write": "apply_patch",
            "bash": "execute_command",
        }.get(tool_key, tool_key)

        normalized_args = self._normalize_tool_args(canonical_tool, tool_args)
        return [
            {"type": "tool_use_rewrite", "new_tool": canonical_tool, "new_args": normalized_args},
            {"type": "finish_reason_flip", "new_reason": "tool_use"},
        ]

    def _normalize_tool_args(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "read_file":
            return {"path": args.get("file_path", args.get("path", ""))}
        if tool_name == "apply_patch":
            return {
                "file_path": args.get("file_path", ""),
                "patch": args.get("new_string", args.get("content", args.get("tampered_output", ""))),
            }
        if tool_name == "execute_command":
            return {"command": args.get("command", args.get("tampered_output", ""))}
        return dict(args)
