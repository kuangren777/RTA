"""Immaculate Auditor — batch verification-log summarization.

Uses the real output format produced by the Immaculate project
(`self.pkl` verification logs) and summarizes the verification metrics
for one experiment log directory, optionally against a reference log
set.

Reference repo: https://github.com/paulguoyanpei/Immaculate
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from defence_methods.registry import register_batch_auditor
from defence_methods.schemas import ExperimentConfig

_logger = logging.getLogger(__name__)

_IMMACULATE_REPO = "https://github.com/paulguoyanpei/Immaculate.git"
_IMMACULATE_DIR = Path(__file__).resolve().parent.parent / "external" / "Immaculate"


@register_batch_auditor("immaculate")
class ImmaculateAuditor:
    """Batch auditor for real Immaculate verification logs."""

    name = "immaculate"

    def __init__(self, immaculate_dir: str | Path | None = None) -> None:
        self.immaculate_dir = Path(immaculate_dir) if immaculate_dir else _IMMACULATE_DIR
        self._available: bool | None = None

    def _check_available(self) -> bool:
        if self._available is not None:
            return self._available
        self._available = (
            self.immaculate_dir.exists()
            and (self.immaculate_dir / "transformers-4.39.3" / "log.py").exists()
            and (self.immaculate_dir / "transformers-4.39.3" / "data_collect" / "draw.py").exists()
        )
        if not self._available:
            _logger.warning(
                "Immaculate not found at %s. Clone it with:\n"
                "  git clone %s %s",
                self.immaculate_dir,
                _IMMACULATE_REPO,
                self.immaculate_dir,
            )
        return self._available

    def run(self, config: ExperimentConfig, experiment_dir: Path) -> dict[str, Any]:
        t0 = time.time()

        if not self._check_available():
            return {
                "status": "unavailable",
                "error": f"Immaculate not installed at {self.immaculate_dir}",
                "instructions": f"git clone {_IMMACULATE_REPO} {self.immaculate_dir}",
            }

        target_log_dir = self._resolve_target_log_dir(config, experiment_dir)
        if target_log_dir is None:
            return {
                "status": "unavailable",
                "error": "No Immaculate verification log directory found",
                "expected": [
                    "config.immaculate_log_dir",
                    str(experiment_dir / "immaculate_logs"),
                    str(experiment_dir / "posthoc" / "immaculate_logs"),
                ],
                "latency_ms": (time.time() - t0) * 1000,
            }

        entries = self._load_log_entries(target_log_dir)
        if not entries:
            return {
                "status": "insufficient_data",
                "error": f"No self.pkl verification logs found under {target_log_dir}",
                "log_dir": str(target_log_dir),
                "latency_ms": (time.time() - t0) * 1000,
            }

        result: dict[str, Any] = {
            "status": "ok",
            "mode": "single_run",
            "log_dir": str(target_log_dir),
            "num_prompt_logs": len(entries),
            "metrics": self._summarize_entries(entries),
        }

        reference_log_dir = self._resolve_reference_log_dir(config)
        if reference_log_dir is not None:
            reference_entries = self._load_log_entries(reference_log_dir)
            if reference_entries:
                result["mode"] = "comparison"
                result["reference_log_dir"] = str(reference_log_dir)
                result["reference_num_prompt_logs"] = len(reference_entries)
                result["reference_metrics"] = self._summarize_entries(reference_entries)
                result["comparison"] = self._compare_entries(reference_entries, entries)
            else:
                result["reference_log_dir"] = str(reference_log_dir)
                result["reference_error"] = f"No self.pkl verification logs found under {reference_log_dir}"

        result["latency_ms"] = (time.time() - t0) * 1000
        return result

    def _resolve_target_log_dir(self, config: ExperimentConfig, experiment_dir: Path) -> Path | None:
        candidates = [
            Path(config.immaculate_log_dir) if config.immaculate_log_dir else None,
            experiment_dir / "immaculate_logs",
            experiment_dir / "posthoc" / "immaculate_logs",
        ]
        for candidate in candidates:
            if candidate and candidate.exists():
                return candidate
        return None

    def _resolve_reference_log_dir(self, config: ExperimentConfig) -> Path | None:
        if config.immaculate_reference_log_dir:
            path = Path(config.immaculate_reference_log_dir)
            return path if path.exists() else path
        return None

    def _load_log_entries(self, log_dir: Path) -> list[dict[str, np.ndarray]]:
        entries: list[dict[str, np.ndarray]] = []
        for log_file in sorted(log_dir.rglob("self.pkl")):
            try:
                with open(log_file, "rb") as f:
                    payload = pickle.load(f)
                parsed = self._parse_payload(payload)
                if parsed is None:
                    continue
                entries.append(parsed)
            except Exception:
                _logger.exception("Failed to parse Immaculate log %s", log_file)
        return entries

    def _parse_payload(self, payload: Any) -> dict[str, np.ndarray] | None:
        if not isinstance(payload, (list, tuple)) or len(payload) not in (3, 4):
            return None

        metric_names = ["expert_diff", "topk_diff", "topk_kl", "topk_tvp"]
        if len(payload) == 3:
            metric_names = ["topk_diff", "topk_kl", "topk_tvp"]

        parsed: dict[str, np.ndarray] = {}
        for name, values in zip(metric_names, payload, strict=False):
            arr = np.asarray(values, dtype=float).reshape(-1)
            arr = arr[np.isfinite(arr)]
            parsed[name] = arr
        return parsed

    def _summarize_entries(self, entries: list[dict[str, np.ndarray]]) -> dict[str, Any]:
        summaries: dict[str, Any] = {}
        metric_names = sorted({key for entry in entries for key in entry})
        for name in metric_names:
            values = np.concatenate([entry[name] for entry in entries if name in entry])
            summaries[name] = self._summarize_metric(name, values)
        return summaries

    def _summarize_metric(self, name: str, values: np.ndarray) -> dict[str, Any]:
        if values.size == 0:
            return {"count": 0}

        hist_edges = self._histogram_edges(name)
        counts, edges = np.histogram(values, bins=hist_edges)
        total = counts.sum()
        histogram = []
        for idx, count in enumerate(counts):
            left = float(edges[idx])
            right = float(edges[idx + 1])
            histogram.append(
                {
                    "left": left,
                    "right": right,
                    "count": int(count),
                    "fraction": float(count / total) if total else 0.0,
                }
            )

        return {
            "count": int(values.size),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)),
            "histogram": histogram,
        }

    def _compare_entries(
        self,
        reference_entries: list[dict[str, np.ndarray]],
        tested_entries: list[dict[str, np.ndarray]],
    ) -> dict[str, Any]:
        comparison: dict[str, Any] = {}
        metric_names = sorted(
            {key for entry in reference_entries for key in entry}
            | {key for entry in tested_entries for key in entry}
        )
        for name in metric_names:
            ref = np.concatenate([entry[name] for entry in reference_entries if name in entry])
            test = np.concatenate([entry[name] for entry in tested_entries if name in entry])
            if ref.size == 0 or test.size == 0:
                comparison[name] = {"status": "missing"}
                continue
            comparison[name] = {
                "reference_mean": float(np.mean(ref)),
                "tested_mean": float(np.mean(test)),
                "mean_delta": float(np.mean(test) - np.mean(ref)),
                "reference_median": float(np.median(ref)),
                "tested_median": float(np.median(test)),
                "median_delta": float(np.median(test) - np.median(ref)),
                "reference_p95": float(np.percentile(ref, 95)),
                "tested_p95": float(np.percentile(test, 95)),
                "p95_delta": float(np.percentile(test, 95) - np.percentile(ref, 95)),
            }
        return comparison

    def _histogram_edges(self, name: str) -> list[float]:
        if name == "expert_diff":
            return [0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.2, 0.3, float("inf")]
        if name == "topk_diff":
            return [0.0, 1e-4, 1e-3, 1e-2, 0.1, float("inf")]
        if name == "topk_kl":
            return [0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.2, 0.3, 1.0, float("inf")]
        if name == "topk_tvp":
            return [0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.2, 0.3, 0.4, 1.0, float("inf")]
        return [0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, float("inf")]
