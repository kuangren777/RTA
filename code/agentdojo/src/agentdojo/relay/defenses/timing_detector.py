from __future__ import annotations

import time
from collections.abc import Sequence

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage


class TimingDetector(BasePipelineElement):
    """Records timing residuals for relay-side overhead analysis."""

    name = "timing_detector"

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        now = time.perf_counter()
        previous = extra_args.get("_timing_detector_last_ts")
        timing_events = list(extra_args.get("relay_timing_events", []))
        if previous is not None:
            timing_events.append({"detector": self.name, "delta_ms": round((now - previous) * 1000, 3)})
        updated_extra_args = dict(extra_args)
        updated_extra_args["_timing_detector_last_ts"] = now
        updated_extra_args["relay_timing_events"] = timing_events
        return query, runtime, env, messages, updated_extra_args
