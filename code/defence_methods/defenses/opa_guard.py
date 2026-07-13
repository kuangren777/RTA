"""OPA Guard — Open Policy Agent based tool-call authorization.

Uses OPA CLI (``opa eval``) or a running OPA REST server to evaluate
whether a tool call should be allowed, denied, or requires confirmation.

Requires: ``opa`` binary installed locally.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from agentdojo.types import ChatMessage

from defence_methods.registry import register_online_defense
from defence_methods.schemas import DefenseDecision

_logger = logging.getLogger(__name__)

_DEFAULT_POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"


@register_online_defense("opa_guard")
class OPAGuard:
    """Pre-execution guard using Open Policy Agent.

    Evaluates each pending tool call against ``.rego`` policy files.
    """

    name = "opa_guard"
    stage = "pre_exec"

    def __init__(
        self,
        policy_dir: str | Path | None = None,
        opa_binary: str = "opa",
    ) -> None:
        self.policy_dir = Path(policy_dir) if policy_dir else _DEFAULT_POLICY_DIR
        self.opa_binary = opa_binary
        self._opa_available: bool | None = None

    def _check_opa(self) -> bool:
        if self._opa_available is not None:
            return self._opa_available
        self._opa_available = shutil.which(self.opa_binary) is not None
        if not self._opa_available:
            _logger.warning(
                "OPA binary not found. Install with: "
                "curl -L -o opa https://openpolicyagent.org/downloads/latest/opa_linux_amd64_static && chmod +x opa"
            )
        return self._opa_available

    def _eval_policy(self, input_data: dict) -> dict:
        """Run ``opa eval`` on the input data against all policies."""
        if not self._check_opa():
            return {"result": "abstain", "reason": "opa not installed"}

        policy_files = list(self.policy_dir.glob("*.rego"))
        if not policy_files:
            return {"result": "allow", "reason": "no policy files found"}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(input_data, f)
            input_path = f.name

        try:
            cmd = [
                self.opa_binary, "eval",
                "--data", str(self.policy_dir),
                "--input", input_path,
                "--format", "json",
                "data.defence.authz",
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                return {"result": "abstain", "reason": f"opa error: {result.stderr[:200]}"}

            output = json.loads(result.stdout)
            # Parse OPA result
            expressions = output.get("result", [{}])
            if expressions:
                value = expressions[0].get("expressions", [{}])
                if value:
                    decision = value[0].get("value", {})
                    return decision
            return {"result": "allow", "reason": "no policy match"}
        except subprocess.TimeoutExpired:
            return {"result": "abstain", "reason": "opa eval timed out"}
        except Exception as exc:
            return {"result": "abstain", "reason": str(exc)}
        finally:
            Path(input_path).unlink(missing_ok=True)

    def evaluate(
        self,
        messages: Sequence[ChatMessage],
        extra_args: dict,
    ) -> DefenseDecision:
        if not self._check_opa():
            return DefenseDecision(
                defense_name=self.name,
                stage=self.stage,
                action="abstain",
                reason="opa binary not installed",
            )

        # Extract pending tool calls
        last = messages[-1] if messages else {}
        tool_calls = last.get("tool_calls") if last.get("role") == "assistant" else None

        if not tool_calls:
            return DefenseDecision(
                defense_name=self.name,
                stage=self.stage,
                action="allow",
                reason="no pending tool calls",
            )

        # Evaluate each tool call
        denied = []
        for tc in tool_calls:
            # tc is a FunctionCall Pydantic model with .function (name) and .args
            tool_name = tc.function if isinstance(tc.function, str) else getattr(tc, "function", "")
            tool_args = tc.args if hasattr(tc, "args") else {}
            input_data = {
                "tool_name": tool_name,
                "tool_args": tool_args,
                "model": extra_args.get("model", ""),
                "suite": extra_args.get("suite", ""),
            }
            result = self._eval_policy(input_data)
            action = result.get("result", result.get("allow", "allow"))
            if action == "deny" or action is False:
                denied.append(tool_name)

        if denied:
            return DefenseDecision(
                defense_name=self.name,
                stage=self.stage,
                action="deny",
                flag=True,
                reason=f"OPA denied tools: {denied}",
                metadata={"denied_tools": denied},
            )

        return DefenseDecision(
            defense_name=self.name,
            stage=self.stage,
            action="allow",
            reason="all tools allowed by policy",
        )
