# registering all proprietary llm models in a constant

from .gpt_llm import GPTLLM
from .gemini_llm import GeminiLLM
from .bed_rock import BedrockLLM
from .claude_llm import ClaudeLLM

#used for closed LLM model registry
MODEL_REGISTRY = {
    # Gemini-1.5
    "gemini-1.5-flash": GeminiLLM,
    "gemini-1.5-pro": GeminiLLM,

    # GPT3.5
    'gpt-3.5-turbo': GPTLLM,
    'gpt-4-turbo': GPTLLM,

    # GPT4o
    'gpt-4o': GPTLLM,
    'gpt-4o-2024-08-06': GPTLLM,
    'gpt-4o-mini': GPTLLM,

    # GPT5
    'gpt-5.4': GPTLLM,

    # claude
    'claude-3-5-sonnet-20240620': ClaudeLLM,
    'claude-opus-4-6': GPTLLM,
    'bedrock/anthropic.claude-3-haiku-20240307-v1:0': BedrockLLM,

    # OpenAI-compatible (Chinese ecosystem + Qwen + Gemini 3.x)
    'minimax-m2.5': GPTLLM,
    'MiniMax-M2.5': GPTLLM,
    'MiniMax-M2.7': GPTLLM,
    'qwen-235b': GPTLLM,
    'Qwen3-235B-A22B': GPTLLM,
    'qwen3-235b-a22b': GPTLLM,
    'glm-5.1': GPTLLM,
    'glm-5': GPTLLM,
    'gemini-3.1-pro': GPTLLM,
    'gemini-3.1-pro-preview': GPTLLM,  # yunwu.ai proxy alias
    'kimi-k2.5': GPTLLM,
    'DeepSeek-R1-0528': GPTLLM,
    'qwen3.5': GPTLLM,
    'qwen3-max': GPTLLM,
    'qwen3.5-plus': GPTLLM,
    'qwen3.6-plus': GPTLLM,
    'mimo-v2-pro': GPTLLM,
}
