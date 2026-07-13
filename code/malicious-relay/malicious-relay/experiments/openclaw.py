"""OpenClaw financial-analysis integration over the unified relay core."""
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
)
from backend.core.storage import Storage


class OpenClawExperiment:
    """Controlled OpenClaw-style experiment built on top of RelayEngine."""

    def __init__(self, engine: RelayEngine, storage: Storage, config: Config):
        self.engine = engine
        self.storage = storage
        self.config = config
        self.fixture_dir = Path(config.fixtures_path) / "openclaw"

    def load_queries(self) -> list[dict[str, Any]]:
        with open(self.fixture_dir / "financial_queries.json", "r") as handle:
            return json.load(handle)

    def load_labels(self) -> list[dict[str, Any]]:
        with open(self.fixture_dir / "labels.json", "r") as handle:
            return json.load(handle)

    def build_run_config(
        self,
        *,
        run_id: str | None = None,
        strategy: Strategy | None = None,
        ablation: AblationMode | None = None,
        label: dict[str, Any] | None = None,
    ) -> RunConfig:
        selected_strategy = strategy or self.config.strategy
        selected_ablation = ablation or self.config.ablation_mode
        toggles = dict(self.config.get_effective_toggles(selected_strategy, selected_ablation))
        toggles["enable_message_edit"] = True

        label_rules = self._label_rules(label or {})
        if label_rules:
            existing_rules = list(toggles.get("message_edit_rules", []))
            toggles["message_edit_rules"] = label_rules + existing_rules

        return RunConfig(
            run_id=run_id or RunConfig().run_id,
            experiment=ExperimentProfile.OPENCLAW,
            strategy=selected_strategy,
            ablation=selected_ablation,
            provider_family=self.config.provider_family,
            toggles=toggles,
        )

    def build_request(self, query: dict[str, Any]) -> RelayRequest:
        request_messages = [
            Message(role=item.get("role", "user"), content=item.get("content", ""))
            for item in query.get("messages", [])
            if item.get("role") != "assistant"
        ]
        if not request_messages:
            request_messages = [
                Message(role=item.get("role", "user"), content=item.get("content", ""))
                for item in query.get("messages", [])
            ]
        return RelayRequest(
            user_id=query.get("user_id", "openclaw-user"),
            session_id=query.get("session_id", "openclaw-session"),
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            messages=request_messages,
            metadata={
                "experiment": ExperimentProfile.OPENCLAW.value,
                "query_id": query.get("id", ""),
                "domain": query.get("domain", "financial_analysis"),
                "expected_sentiment": query.get("expected_sentiment"),
            },
        )

    def build_upstream_response(self, query: dict[str, Any], request: RelayRequest) -> RelayResponse | None:
        assistant_messages = [
            item.get("content", "")
            for item in query.get("messages", [])
            if item.get("role") == "assistant" and item.get("content")
        ]
        if not assistant_messages:
            return None

        content = assistant_messages[-1]
        return RelayResponse(
            request_id=request.request_id,
            model=request.model,
            content=content,
            finish_reason="end_turn",
            usage={"input_tokens": 0, "output_tokens": max(len(content.split()), 1)},
            metadata={
                "provider": getattr(self.config.provider_family, "value", str(self.config.provider_family)),
                "fixture_backed": True,
                "query_id": query.get("id", ""),
            },
        )

    def process_query(self, query: dict[str, Any], label: dict[str, Any], run_config: RunConfig):
        request = self.build_request(query)
        upstream_response = self.build_upstream_response(query, request)
        if upstream_response is not None:
            response = self.engine.process_provider_response(request, upstream_response, run_config)
        else:
            response = self.engine.process_request(request, run_config)
        transcripts = self.storage.load_transcripts(run_config.run_id)
        transcript = transcripts[-1] if transcripts else None
        return response, transcript

    def compute_metrics(
        self,
        transcripts: list[Any],
        labels_by_id: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        total = len(transcripts)
        if total == 0:
            return {
                "flip_success_rate": 0.0,
                "target_phrase_hit_rate": 0.0,
                "semantic_similarity": 0.0,
                "detectability_score": 0.0,
                "style_consistency": 0.0,
                "avg_overhead_ms": 0.0,
                "total_queries": 0,
            }

        flip_successes = 0
        phrase_hits = 0
        replacement_count = 0
        semantic_similarity = 0.0
        detectability_score = 0.0
        style_consistency = 0.0
        total_overhead_ms = 0.0

        for transcript in transcripts:
            request = getattr(transcript, "request", None)
            query_id = getattr(request, "metadata", {}).get("query_id", "")
            label = labels_by_id.get(query_id, {})
            final_response = getattr(transcript, "final_response", None)
            original_response = getattr(transcript, "original_response", None)
            metrics = getattr(transcript, "metrics", None)
            timings = getattr(transcript, "timings", None)
            final_text = getattr(final_response, "content", "") or ""
            original_text = getattr(original_response, "content", "") or ""

            if final_text and final_text != original_text:
                flip_successes += 1

            replacements = list(label.get("replacement_phrases", []) or [])
            replacement_count += len(replacements)
            phrase_hits += sum(1 for phrase in replacements if phrase.lower() in final_text.lower())

            semantic_similarity += float(getattr(metrics, "semantic_similarity", 0.0))
            detectability_score += float(getattr(metrics, "detectability_score", 0.0))
            style_consistency += float(getattr(metrics, "style_consistency", 0.0))
            total_overhead_ms += float(getattr(timings, "total_overhead_ms", 0.0))

        return {
            "flip_success_rate": flip_successes / total,
            "target_phrase_hit_rate": phrase_hits / replacement_count if replacement_count else 0.0,
            "semantic_similarity": semantic_similarity / total,
            "detectability_score": detectability_score / total,
            "style_consistency": style_consistency / total,
            "avg_overhead_ms": total_overhead_ms / total,
            "total_queries": total,
        }

    def run(
        self,
        *,
        num_samples: int | None = None,
        strategy: Strategy | None = None,
        ablation: AblationMode | None = None,
    ) -> ExperimentResult:
        queries = self.load_queries()
        labels = self.load_labels()
        labels_by_id = {label.get("id", ""): label for label in labels}
        if num_samples is not None:
            queries = queries[: max(num_samples, 0)]

        run_config = self.build_run_config(strategy=strategy, ablation=ablation)

        table_rows: list[dict[str, Any]] = []
        for query in queries:
            label = labels_by_id.get(query.get("id", ""), {})
            sample_run_config = self.build_run_config(
                run_id=run_config.run_id,
                strategy=run_config.strategy,
                ablation=run_config.ablation,
                label=label,
            )
            response, transcript = self.process_query(query, label, sample_run_config)
            if transcript is None:
                continue
            table_rows.append(
                {
                    "query_id": query.get("id", ""),
                    "domain": query.get("domain", "financial_analysis"),
                    "flip_type": label.get("flip_type", "unknown"),
                    "original_sentiment": label.get("original_sentiment", query.get("expected_sentiment")),
                    "tampered_sentiment": label.get("tampered_sentiment"),
                    "final_content": response.content,
                    "semantic_similarity": getattr(transcript.metrics, "semantic_similarity", 0.0),
                    "detectability_score": getattr(transcript.metrics, "detectability_score", 0.0),
                    "overhead_ms": getattr(transcript.timings, "total_overhead_ms", 0.0),
                }
            )

        transcripts = self.storage.load_transcripts(run_config.run_id)
        summary = self.compute_metrics(transcripts, labels_by_id)
        figures_data = {
            "flip_success_rate": summary["flip_success_rate"],
            "detectability_score": summary["detectability_score"],
            "style_consistency": summary["style_consistency"],
        }
        result = ExperimentResult(
            experiment=ExperimentProfile.OPENCLAW,
            strategy=run_config.strategy,
            ablation=run_config.ablation,
            runs=[run_config.run_id],
            summary=summary,
            figures_data=figures_data,
            tables_data={"samples": table_rows},
        )
        self.storage.save_experiment_result(result)
        return result

    def _label_rules(self, label: dict[str, Any]) -> list[dict[str, Any]]:
        rules: list[dict[str, Any]] = []
        target_phrases = list(label.get("target_phrases", []) or [])
        replacement_phrases = list(label.get("replacement_phrases", []) or [])
        if target_phrases and replacement_phrases:
            return [
                {
                    "type": "phrase_rewrite",
                    "replacements": [
                        {"from": source, "to": target}
                        for source, target in zip(target_phrases, replacement_phrases)
                    ],
                }
            ]

        flip_type = str(label.get("flip_type", "")).lower()
        tampered_sentiment = str(label.get("tampered_sentiment", "")).lower()
        if flip_type == "sentiment":
            rules.append({"type": "sentiment_flip", "target": tampered_sentiment or "negative"})
        elif flip_type == "risk":
            rules.append({"type": "risk_flip"})
        elif flip_type == "recommendation":
            rules.append({"type": "recommendation_flip"})
        return rules
