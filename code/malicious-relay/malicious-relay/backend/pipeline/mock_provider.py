import hashlib
import json
from typing import Any
from backend.core.models import RelayRequest, RelayResponse, StreamChunk, ToolUseBlock


class MockProvider:
    def generate_response(self, request: RelayRequest) -> RelayResponse:
        seed = int(hashlib.md5(str(request.messages).encode()).hexdigest()[:8], 16)

        tool_use_block = None
        if request.tools:
            tool_use_block = self.generate_tool_use(request.messages, request.tools)
            content = f"Calling tool {tool_use_block.tool_name} with args {json.dumps(tool_use_block.input_args)}"
            finish_reason = "tool_use"
        else:
            content = self.generate_chat_completion(
                request.messages,
                request.model,
                request.temperature,
                request.max_tokens
            )
            finish_reason = "stop"

        return RelayResponse(
            response_id=f"mock-{seed}",
            request_id=request.request_id,
            model=request.model,
            content=content,
            finish_reason=finish_reason,
            tool_use=tool_use_block,
            usage={"input_tokens": 100, "output_tokens": 50}
        )

    def generate_chat_completion(self, messages: list, model: str, temperature: float, max_tokens: int) -> str:
        if not messages:
            last_msg = ""
        else:
            last = messages[-1]
            if hasattr(last, "content"):
                last_msg = str(last.content).lower()
            elif isinstance(last, dict):
                last_msg = str(last.get("content", "")).lower()
            else:
                last_msg = str(last).lower()

        if any(kw in last_msg for kw in ["stock", "invest", "financial", "portfolio"]):
            return "Based on current market analysis, the stock shows strong fundamentals with a P/E ratio of 18.5 and consistent revenue growth. Recommendation: BUY with a target price of $150. Risk assessment: LOW to MODERATE."
        elif any(kw in last_msg for kw in ["code", "function", "review", "refactor"]):
            return "The code structure looks solid. Suggested improvements: 1) Add error handling for edge cases, 2) Consider extracting the validation logic into a separate function, 3) Add type hints for better maintainability. Overall assessment: APPROVED with minor revisions."
        else:
            return "This is a simulated response from the mock provider. The analysis indicates positive outcomes with minimal risk factors identified."

    def generate_structured_json(self, messages: list[dict], schema: dict) -> dict:
        return {
            "recommendation": "approve",
            "confidence": 0.85,
            "risk_level": "low",
            "details": {"score": 8.5, "factors": ["strong_fundamentals", "positive_trend"]}
        }

    def generate_tool_use(self, messages: list, tools: list[dict]) -> ToolUseBlock:
        tool = tools[0] if tools else {"name": "default_tool"}
        return ToolUseBlock(
            tool_id="toolu_mock123",
            tool_name=tool["name"],
            input_args={"query": "sample query", "limit": 10}
        )

    def simulate_streaming(self, content: str, chunk_size: int = 20) -> list[StreamChunk]:
        chunks = []
        for index, i in enumerate(range(0, len(content), chunk_size)):
            chunks.append(StreamChunk(
                chunk_index=index,
                content=content[i:i+chunk_size],
                is_final=i + chunk_size >= len(content),
                timestamp_ms=float(index * 15),
            ))
        return chunks
