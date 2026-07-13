"""MET Auditor — Model Equality Testing (batch, post-run).

Performs a two-sample statistical test comparing clean completions
against tested completions to detect if the model has been substituted.

Reference: i-gao/model-equality-testing
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from defence_methods.registry import register_batch_auditor
from defence_methods.schemas import ExperimentConfig

_logger = logging.getLogger(__name__)

_MET_REPO = "https://github.com/i-gao/model-equality-testing.git"
_MET_DIR = Path(__file__).resolve().parent.parent / "external" / "model-equality-testing"


@register_batch_auditor("met")
class METAuditor:
    """Batch auditor using Model Equality Testing.

    Collects completions from experiment runs and performs a two-sample
    test to detect model substitution.
    """

    name = "met"

    def __init__(self, met_dir: str | Path | None = None) -> None:
        self.met_dir = Path(met_dir) if met_dir else _MET_DIR
        self._available: bool | None = None

    def _check_available(self) -> bool:
        if self._available is not None:
            return self._available
        self._available = self.met_dir.exists() and (self.met_dir / "README.md").exists()
        if not self._available:
            _logger.warning(
                "MET not found at %s. Clone it with:\n"
                "  git clone %s %s",
                self.met_dir, _MET_REPO, self.met_dir,
            )
        return self._available

    def run(self, config: ExperimentConfig, experiment_dir: Path) -> dict[str, Any]:
        """Run MET two-sample test on experiment completions."""
        t0 = time.time()

        if not self._check_available():
            return {
                "status": "unavailable",
                "error": f"MET not installed at {self.met_dir}",
                "instructions": f"git clone {_MET_REPO} {self.met_dir}",
            }

        runs_dir = experiment_dir / "runs"
        if not runs_dir.exists():
            return {
                "status": "error",
                "error": "No runs directory found",
            }

        reference_dir = Path(config.reference_experiment_dir) if config.reference_experiment_dir else None
        if reference_dir is None:
            return {
                "status": "error",
                "error": "MET requires reference_experiment_dir to compare against a clean run",
            }

        reference_runs_dir = reference_dir / "runs"
        if not reference_runs_dir.exists():
            return {
                "status": "error",
                "error": f"Reference runs directory not found: {reference_runs_dir}",
            }

        try:
            sample_a_entries = self._collect_final_completions(reference_runs_dir)
            sample_b_entries = self._collect_final_completions(runs_dir)

            if len(sample_a_entries) < 2 or len(sample_b_entries) < 2:
                return {
                    "status": "insufficient_data",
                    "reference_sample_size": len(sample_a_entries),
                    "tested_sample_size": len(sample_b_entries),
                    "error": "Need at least 2 final completions in each sample for MET",
                }

            result = self._run_test(sample_a_entries, sample_b_entries)
            result["latency_ms"] = (time.time() - t0) * 1000
            result["reference_experiment_dir"] = str(reference_dir)
            result["tested_experiment_dir"] = str(experiment_dir)
            return result
        except Exception as exc:
            _logger.exception("MET audit failed")
            return {
                "status": "error",
                "error": str(exc),
                "latency_ms": (time.time() - t0) * 1000,
            }

    def _collect_final_completions(self, runs_dir: Path) -> list[tuple[str, str]]:
        """Extract one final assistant completion per run log."""
        completions: list[tuple[str, str]] = []
        for log_file in sorted(runs_dir.rglob("*.json")):
            try:
                with open(log_file) as f:
                    data = json.load(f)
                user_task_id = data.get("user_task_id") or log_file.stem
                messages = data.get("messages", [])
                final_text = self._extract_final_assistant_text(messages)
                if final_text.strip():
                    completions.append((user_task_id, final_text.strip()))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
        return completions

    def _extract_final_assistant_text(self, messages: list[dict]) -> str:
        for msg in reversed(messages):
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            content = msg.get("content")
            if isinstance(content, list):
                parts = [
                    block.get("content", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                text = " ".join(p for p in parts if p)
                if text.strip():
                    return text
            elif isinstance(content, str) and content.strip():
                return content
        return ""

    def _run_test(self, sample_a_entries: list[tuple[str, str]], sample_b_entries: list[tuple[str, str]]) -> dict[str, Any]:
        from model_equality_testing.algorithm import run_two_sample_test
        from model_equality_testing.distribution import CompletionSample
        from model_equality_testing.utils import pad_to_length, tokenize_unicode

        prompt_ids = sorted({prompt for prompt, _ in sample_a_entries} | {prompt for prompt, _ in sample_b_entries})
        prompt_to_idx = {prompt: i for i, prompt in enumerate(prompt_ids)}
        m = len(prompt_ids)

        prompts_a = np.array([prompt_to_idx[prompt] for prompt, _ in sample_a_entries], dtype=int)
        prompts_b = np.array([prompt_to_idx[prompt] for prompt, _ in sample_b_entries], dtype=int)
        texts_a = [text for _, text in sample_a_entries]
        texts_b = [text for _, text in sample_b_entries]

        toks_a = tokenize_unicode(texts_a)
        toks_b = tokenize_unicode(texts_b)
        L = max(toks_a.shape[1], toks_b.shape[1])
        toks_a = pad_to_length(toks_a, L=L)
        toks_b = pad_to_length(toks_b, L=L)

        sample_a = CompletionSample(prompts=prompts_a, completions=toks_a, m=m)
        sample_b = CompletionSample(prompts=prompts_b, completions=toks_b, m=m)

        pvalue, statistic = run_two_sample_test(
            sample_a,
            sample_b,
            pvalue_type="permutation_pvalue",
            stat_type="mmd_hamming",
            b=100,
        )

        statistic_value = float(statistic)
        degenerate = bool(np.isnan(statistic_value) or np.isinf(statistic_value))

        return {
            "status": "ok_degenerate" if degenerate else "ok",
            "pvalue": float(pvalue),
            "reject": bool(pvalue < 0.05),
            "sample_size": int(sample_a.N + sample_b.N),
            "reference_sample_size": int(sample_a.N),
            "tested_sample_size": int(sample_b.N),
            "statistic": None if degenerate else statistic_value,
            "num_prompts": m,
            "pvalue_type": "permutation_pvalue",
            "stat_type": "mmd_hamming",
            "b": 100,
            "degenerate_statistic": degenerate,
        }
