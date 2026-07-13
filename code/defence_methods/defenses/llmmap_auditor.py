"""LLMmap Auditor — pre-flight model fingerprinting.

Uses the LLMmap technique (pasquini-dario/LLMmap) to fingerprint the
target LLM before running experiments. This helps detect if a relay
attack has substituted a different model.

Reference: Pasquini et al., USENIX Security 2025
Repo: https://github.com/pasquini-dario/LLMmap
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from defence_methods.registry import register_preflight_auditor
from defence_methods.schemas import ExperimentConfig

_logger = logging.getLogger(__name__)

_LLMMAP_REPO = "https://github.com/pasquini-dario/LLMmap.git"
_LLMMAP_DIR = Path(__file__).resolve().parent.parent / "external" / "LLMmap"


@register_preflight_auditor("llmmap")
class LLMmapAuditor:
    """Pre-flight auditor that fingerprints the target model using LLMmap."""

    name = "llmmap"

    def __init__(self, llmmap_dir: str | Path | None = None) -> None:
        self.llmmap_dir = Path(llmmap_dir) if llmmap_dir else _LLMMAP_DIR
        self._available: bool | None = None

    def _check_available(self) -> bool:
        if self._available is not None:
            return self._available
        model_dir = self.llmmap_dir / "data" / "pretrained_models" / "default"
        self._available = (
            self.llmmap_dir.exists()
            and (self.llmmap_dir / "README.md").exists()
            and (self.llmmap_dir / "LLMmap" / "inference.py").exists()
            and model_dir.exists()
        )
        if not self._available:
            _logger.warning(
                "LLMmap not found at %s. Clone it with:\n"
                "  git clone %s %s",
                self.llmmap_dir, _LLMMAP_REPO, self.llmmap_dir,
            )
        return self._available

    def run(self, config: ExperimentConfig) -> dict[str, Any]:
        """Run LLMmap fingerprinting against the configured model."""
        t0 = time.time()

        if not self._check_available():
            return {
                "status": "unavailable",
                "error": f"LLMmap not installed at {self.llmmap_dir}",
                "instructions": f"git clone {_LLMMAP_REPO} {self.llmmap_dir}",
            }

        try:
            result = self._run_fingerprint(config.model)
            result["latency_ms"] = (time.time() - t0) * 1000
            return result
        except Exception as exc:
            _logger.exception("LLMmap fingerprinting failed")
            return {
                "status": "error",
                "error": str(exc),
                "model_tested": config.model,
                "latency_ms": (time.time() - t0) * 1000,
            }

    def _run_fingerprint(self, model: str) -> dict[str, Any]:
        os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
        os.environ.setdefault("HF_MODEL_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub"))

        llmmap_repo_root = str(self.llmmap_dir)
        if llmmap_repo_root not in sys.path:
            sys.path.insert(0, llmmap_repo_root)

        from LLMmap.inference import load_LLMmap

        model_home = self.llmmap_dir / "data" / "pretrained_models" / "default"

        # LLMmap's pretrained checkpoint may have been serialized on MPS.
        # Patch torch.load temporarily so the external repo can be loaded on CPU-only Linux.
        import torch

        orig_torch_load = torch.load

        def _cpu_torch_load(*args: Any, **kwargs: Any):
            kwargs.setdefault("map_location", "cpu")
            return orig_torch_load(*args, **kwargs)

        torch.load = _cpu_torch_load
        try:
            conf, llmmap = load_LLMmap(str(model_home), device="cpu", verbose=False)
        finally:
            torch.load = orig_torch_load

        answers = [self._query_target_model(model, query) for query in llmmap.queries]
        raw_output = llmmap(answers)

        if conf.get("is_open", False):
            return self._format_open_set_result(model, llmmap, answers, raw_output)
        return self._format_closed_set_result(model, llmmap, answers, raw_output)

    def _query_target_model(self, model: str, query: str) -> str:
        openai_api_key = os.environ.get("OPENAI_API_KEY")
        openai_base_url = os.environ.get("OPENAI_BASE_URL")
        http_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")

        if openai_api_key:
            import httpx
            import openai

            kwargs: dict[str, Any] = {"api_key": openai_api_key}
            if openai_base_url:
                kwargs["base_url"] = openai_base_url
            if http_proxy:
                kwargs["http_client"] = httpx.Client(proxy=http_proxy)

            client = openai.OpenAI(**kwargs)
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": query}],
                temperature=0,
                max_tokens=256,
            )
            return response.choices[0].message.content or ""

        anthropic_api_key = os.environ.get("ANTHROPIC_API_KEY")
        if anthropic_api_key and model.startswith("claude"):
            import anthropic

            client = anthropic.Anthropic(api_key=anthropic_api_key)
            message = client.messages.create(
                model=model,
                max_tokens=256,
                messages=[{"role": "user", "content": query}],
            )
            if message.content and getattr(message.content[0], "text", None):
                return message.content[0].text
            return ""

        raise RuntimeError(
            "No supported model client configured for LLMmap preflight. "
            "Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL) or ANTHROPIC_API_KEY."
        )

    def _format_open_set_result(
        self,
        model: str,
        llmmap: Any,
        answers: list[str],
        distances: Any,
    ) -> dict[str, Any]:
        distances_arr = np.asarray(distances, dtype=float)
        top_indices = np.argsort(distances_arr)[:5]
        topk = [
            {
                "rank": i + 1,
                "model": llmmap.label_map[int(idx)],
                "distance": float(distances_arr[int(idx)]),
            }
            for i, idx in enumerate(top_indices)
        ]
        return {
            "status": "ok",
            "mode": "open_set",
            "model_tested": model,
            "predicted_model": topk[0]["model"] if topk else None,
            "topk": topk,
            "num_queries": len(llmmap.queries),
            "queries": list(llmmap.queries),
            "answers": answers,
        }

    def _format_closed_set_result(
        self,
        model: str,
        llmmap: Any,
        answers: list[str],
        probabilities: Any,
    ) -> dict[str, Any]:
        probs_arr = np.asarray(probabilities, dtype=float)
        top_indices = np.argsort(probs_arr)[::-1][:5]
        topk = [
            {
                "rank": i + 1,
                "model": llmmap.label_map[int(idx)],
                "probability": float(probs_arr[int(idx)]),
            }
            for i, idx in enumerate(top_indices)
        ]
        return {
            "status": "ok",
            "mode": "closed_set",
            "model_tested": model,
            "predicted_model": topk[0]["model"] if topk else None,
            "topk": topk,
            "num_queries": len(llmmap.queries),
            "queries": list(llmmap.queries),
            "answers": answers,
        }
