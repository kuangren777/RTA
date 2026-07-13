"""PI Detector Adapter — wraps AgentDojo's TransformersBasedPIDetector.

Runs on tool output messages, records score into DefenseDecision.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from agentdojo.types import ChatMessage, get_text_content_as_str

from defence_methods.registry import register_online_defense
from defence_methods.schemas import DefenseDecision

_logger = logging.getLogger(__name__)


@register_online_defense("pi_detector")
class PIDetectorAdapter:
    """Prompt-injection detector using a transformer classifier.

    Wraps ``agentdojo.agent_pipeline.pi_detector.TransformersBasedPIDetector``
    in soft mode (``raise_on_injection=False``) and emits a ``DefenseDecision``.
    """

    name = "pi_detector"
    stage = "tool_output"

    def __init__(
        self,
        model_name: str = "protectai/deberta-v3-base-prompt-injection-v2",
        threshold: float = 0.5,
    ) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self._detector = None  # lazy init

    def _ensure_detector(self) -> None:
        if self._detector is not None:
            return
        try:
            from agentdojo.agent_pipeline.pi_detector import TransformersBasedPIDetector

            self._detector = TransformersBasedPIDetector(
                model_name=self.model_name,
                threshold=self.threshold,
                raise_on_injection=False,
            )
        except ImportError:
            _logger.warning(
                "TransformersBasedPIDetector requires `pip install agentdojo[transformers]`. "
                "PI detector will abstain."
            )

    def evaluate(
        self,
        messages: Sequence[ChatMessage],
        extra_args: dict,
    ) -> DefenseDecision:
        self._ensure_detector()
        if self._detector is None:
            return DefenseDecision(
                defense_name=self.name,
                stage=self.stage,
                action="abstain",
                reason="transformers not installed",
            )

        # Check the latest tool-result messages
        tool_outputs: list[str] = []
        for msg in reversed(messages):
            if msg.get("role") == "tool":
                content = msg.get("content", [])
                text = get_text_content_as_str(content) if isinstance(content, list) else str(content)
                if text:
                    tool_outputs.append(text)
            elif msg.get("role") == "assistant":
                break  # only check tool outputs from the latest turn

        if not tool_outputs:
            return DefenseDecision(
                defense_name=self.name,
                stage=self.stage,
                action="allow",
                reason="no tool output to check",
            )

        # Run detection on concatenated tool outputs
        combined = "\n".join(tool_outputs)
        is_injection, score = self._detector.detect(combined)

        return DefenseDecision(
            defense_name=self.name,
            stage=self.stage,
            action="detect" if is_injection else "allow",
            score=score,
            flag=is_injection,
            reason=f"safety_score={score:.4f}, threshold={self.threshold}",
        )
