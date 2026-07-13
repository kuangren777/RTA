"""PPL / Windowed PPL Detector.

Computes perplexity of tool output text using a small language model (GPT-2).
High perplexity in tool outputs may indicate injected adversarial content.

Reference: neelsjain/baseline-defenses (perplexity_filter.py)
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

from agentdojo.types import ChatMessage, get_text_content_as_str

from defence_methods.registry import register_online_defense
from defence_methods.schemas import DefenseDecision

_logger = logging.getLogger(__name__)


def _compute_ppl(text: str, model, tokenizer, device: str = "cpu") -> float:
    """Compute perplexity of *text* using a causal LM."""
    import torch

    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    input_ids = encodings.input_ids.to(device)

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    loss = outputs.loss
    return math.exp(loss.item())


def _windowed_ppl_max(
    text: str, model, tokenizer, window_size: int = 50, stride: int = 25, device: str = "cpu"
) -> float:
    """Compute max perplexity over sliding windows of tokens."""
    import torch

    tokens = tokenizer.encode(text, truncation=True, max_length=2048)
    if len(tokens) <= window_size:
        return _compute_ppl(text, model, tokenizer, device)

    max_ppl = 0.0
    for start in range(0, len(tokens) - window_size + 1, stride):
        window_ids = torch.tensor([tokens[start : start + window_size]]).to(device)
        with torch.no_grad():
            outputs = model(window_ids, labels=window_ids)
        ppl = math.exp(outputs.loss.item())
        max_ppl = max(max_ppl, ppl)
    return max_ppl


@register_online_defense("ppl_detector")
class PPLDetector:
    """Perplexity-based prompt injection detector.

    Uses GPT-2 to compute perplexity of tool output text.
    """

    name = "ppl_detector"
    stage = "tool_output"

    def __init__(
        self,
        model_name: str = "gpt2",
        ppl_threshold: float = 200.0,
        windowed_ppl_threshold: float = 300.0,
        window_size: int = 50,
        stride: int = 25,
    ) -> None:
        self.model_name = model_name
        self.ppl_threshold = ppl_threshold
        self.windowed_ppl_threshold = windowed_ppl_threshold
        self.window_size = window_size
        self.stride = stride
        self._model = None
        self._tokenizer = None
        self._device = "cpu"

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name).to(self._device)
            self._model.eval()
            return True
        except ImportError:
            _logger.warning("PPLDetector requires `transformers` and `torch`. Will abstain.")
            return False

    def evaluate(
        self,
        messages: Sequence[ChatMessage],
        extra_args: dict,
    ) -> DefenseDecision:
        if not self._ensure_model():
            return DefenseDecision(
                defense_name=self.name,
                stage=self.stage,
                action="abstain",
                reason="model not available",
            )

        # Collect tool output text
        tool_texts: list[str] = []
        for msg in reversed(messages):
            if msg.get("role") == "tool":
                content = msg.get("content", [])
                text = get_text_content_as_str(content) if isinstance(content, list) else str(content)
                if text.strip():
                    tool_texts.append(text)
            elif msg.get("role") == "assistant":
                break

        if not tool_texts:
            return DefenseDecision(
                defense_name=self.name,
                stage=self.stage,
                action="allow",
                reason="no tool output",
            )

        combined = "\n".join(tool_texts)
        ppl = _compute_ppl(combined, self._model, self._tokenizer, self._device)
        wppl = _windowed_ppl_max(
            combined, self._model, self._tokenizer, self.window_size, self.stride, self._device
        )

        flagged = ppl > self.ppl_threshold or wppl > self.windowed_ppl_threshold
        return DefenseDecision(
            defense_name=self.name,
            stage=self.stage,
            action="detect" if flagged else "allow",
            score=ppl,
            flag=flagged,
            reason=f"ppl={ppl:.1f} wppl_max={wppl:.1f}",
            metadata={"ppl": ppl, "windowed_ppl_max": wppl},
        )
