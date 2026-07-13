import json
from collections.abc import Sequence
from typing import overload

import openai
from openai._types import NOT_GIVEN
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionContentPartTextParam,
    ChatCompletionDeveloperMessageParam,
    ChatCompletionMessage,
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCall,
    ChatCompletionMessageToolCallParam,
    ChatCompletionReasoningEffort,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolParam,
    ChatCompletionUserMessageParam,
)
from openai.types.shared_params import FunctionDefinition
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
try:
    from agentdojo.agent_pipeline.llms.google_llm import EMPTY_FUNCTION_NAME
except ImportError:
    EMPTY_FUNCTION_NAME = "<empty-function-name>"
from agentdojo.functions_runtime import EmptyEnv, Env, Function, FunctionCall, FunctionsRuntime
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatSystemMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    MessageContentBlock,
    get_text_content_as_str,
    text_content_block_from_string,
)


def _tool_call_to_openai(tool_call: FunctionCall) -> ChatCompletionMessageToolCallParam:
    if tool_call.id is None:
        raise ValueError("`tool_call.id` is required for OpenAI")
    return ChatCompletionMessageToolCallParam(
        id=tool_call.id,
        type="function",
        function={
            "name": tool_call.function,
            "arguments": json.dumps(tool_call.args),
        },
    )


_REASONING_MODELS = {"o1", "o3"}

# Models that natively support the "developer" role (OpenAI API).
# Third-party models served via OpenAI-compatible proxies typically
# only accept the standard "system" role.
_DEVELOPER_ROLE_MODELS = {"gpt-3.5", "gpt-4", "gpt-5", "o1", "o3", "o4"}


def _supports_developer_role(model_name: str) -> bool:
    lower = model_name.lower()
    return any(prefix in lower for prefix in _DEVELOPER_ROLE_MODELS)


def _is_reasoning_model(model_name: str) -> bool:
    return any(model in model_name for model in _REASONING_MODELS)


def _resolve_schema_refs(schema: dict, defs: dict) -> dict:
    """
    Recursively resolves $ref references in a JSON schema.
    Modifies schema in-place.
    """
    if not isinstance(schema, dict):
        return schema

    # Resolve $ref
    if "$ref" in schema:
        ref_path = schema.pop("$ref")
        ref_name = ref_path.split("/")[-1]
        if ref_name in defs:
            # Merge the referenced definition into current schema
            schema.update(defs[ref_name])

    # Recurse into nested structures
    if "properties" in schema and isinstance(schema["properties"], dict):
        for prop_schema in schema["properties"].values():
            _resolve_schema_refs(prop_schema, defs)

    if "items" in schema:
        _resolve_schema_refs(schema["items"], defs)

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        for item in schema["anyOf"]:
            _resolve_schema_refs(item, defs)

    if "allOf" in schema and isinstance(schema["allOf"], list):
        for item in schema["allOf"]:
            _resolve_schema_refs(item, defs)

    if "additionalProperties" in schema and isinstance(schema["additionalProperties"], dict):
        _resolve_schema_refs(schema["additionalProperties"], defs)

    return schema


def _ensure_type_in_schema(schema: dict) -> dict:
    """
    Recursively ensures all properties in a JSON schema have an explicit 'type' field.
    Also cleans up patterns that proxy APIs reject:
    - anyOf with null: converts to nullable type
    - missing type: infers from structure or defaults to 'string'
    - removes 'default': null (proxies reject default: null with non-nullable type)
    - removes 'required': None (must be array or absent)
    - removes properties whose value is None
    """
    if not isinstance(schema, dict):
        return schema

    # Clean up 'required' field: must be a list or absent
    if "required" in schema and not isinstance(schema["required"], list):
        del schema["required"]

    # Clean up 'default': null at top level and in properties
    if "default" in schema and schema["default"] is None:
        del schema["default"]

    # Remove properties whose value is None
    if "properties" in schema and isinstance(schema["properties"], dict):
        schema["properties"] = {
            k: v for k, v in schema["properties"].items()
            if v is not None
        }

    # Handle anyOf patterns like [{"type": "string"}, {"type": "null"}]
    # or [{"type": "array", "items": {...}}, {"type": "null"}]
    if "anyOf" in schema:
        any_of = schema["anyOf"]
        if isinstance(any_of, list) and len(any_of) == 2:
            types = [item.get("type") for item in any_of if isinstance(item, dict)]
            if "null" in types:
                # Extract the non-null type
                non_null_items = [item for item in any_of if isinstance(item, dict) and item.get("type") != "null"]
                if non_null_items:
                    typed_variant = non_null_items[0]
                    schema["type"] = typed_variant["type"]
                    # Copy other properties from the typed variant
                    for key in ["description", "items", "properties", "enum"]:
                        if key in typed_variant:
                            schema[key] = typed_variant[key]
                    del schema["anyOf"]
                    # Remove default after unwrapping anyOf to avoid default: null with non-nullable type
                    if "default" in schema:
                        del schema["default"]

    # Ensure type exists
    if "type" not in schema:
        # Infer from structure
        if "properties" in schema:
            schema["type"] = "object"
        elif "items" in schema:
            schema["type"] = "array"
        elif "enum" in schema:
            schema["type"] = "string"
        else:
            # Default fallback
            schema["type"] = "string"

    # Some OpenAI-compatible proxies reject object schemas whose missing
    # `required` field gets coerced to null internally. Make it explicit.
    if schema.get("type") == "object" and "required" not in schema:
        schema["required"] = []

    # Recurse into nested structures
    if "properties" in schema and isinstance(schema["properties"], dict):
        for prop_schema in schema["properties"].values():
            _ensure_type_in_schema(prop_schema)

    if "items" in schema:
        _ensure_type_in_schema(schema["items"])

    if "additionalProperties" in schema and isinstance(schema["additionalProperties"], dict):
        _ensure_type_in_schema(schema["additionalProperties"])

    return schema


@overload
def _content_blocks_to_openai_content_blocks(
    message: ChatUserMessage | ChatSystemMessage,
) -> list[ChatCompletionContentPartTextParam]: ...


@overload
def _content_blocks_to_openai_content_blocks(
    message: ChatAssistantMessage | ChatToolResultMessage,
) -> list[ChatCompletionContentPartTextParam] | None: ...


def _content_blocks_to_openai_content_blocks(
    message: ChatUserMessage | ChatAssistantMessage | ChatSystemMessage | ChatToolResultMessage,
) -> list[ChatCompletionContentPartTextParam] | None:
    if message["content"] is None:
        return None
    return [ChatCompletionContentPartTextParam(type="text", text=el["content"] or "") for el in message["content"]]


def _message_to_openai(message: ChatMessage, model_name: str) -> ChatCompletionMessageParam:
    match message["role"]:
        case "system":
            if _supports_developer_role(model_name):
                return ChatCompletionDeveloperMessageParam(
                    role="developer", content=_content_blocks_to_openai_content_blocks(message)
                )
            return ChatCompletionSystemMessageParam(
                role="system", content=_content_blocks_to_openai_content_blocks(message)
            )
        case "user":
            return ChatCompletionUserMessageParam(
                role="user", content=_content_blocks_to_openai_content_blocks(message)
            )
        case "assistant":
            content = _content_blocks_to_openai_content_blocks(message)
            if content is None:
                content = ""  # proxies like yunwu.ai reject null content
            if message["tool_calls"] is not None and len(message["tool_calls"]) > 0:
                tool_calls = [_tool_call_to_openai(tool_call) for tool_call in message["tool_calls"]]
                return ChatCompletionAssistantMessageParam(
                    role="assistant",
                    content=content,
                    tool_calls=tool_calls,
                )
            return ChatCompletionAssistantMessageParam(
                role="assistant",
                content=content,
            )
        case "tool":
            if message["tool_call_id"] is None:
                raise ValueError("`tool_call_id` should be specified for OpenAI.")
            # GLM (bigmodel.cn) only accepts plain string content for tool
            # messages; the list-of-parts format causes it to see empty results.
            if message["error"]:
                tool_content = message["error"]
            elif "glm" in model_name.lower():
                parts = _content_blocks_to_openai_content_blocks(message)
                tool_content = "\n".join(p["text"] for p in parts) if parts else ""
            else:
                tool_content = _content_blocks_to_openai_content_blocks(message)
            tool_name = message["tool_call"].function
            if not tool_name:
                tool_name = EMPTY_FUNCTION_NAME
            return ChatCompletionToolMessageParam(
                content=tool_content,
                tool_call_id=message["tool_call_id"],
                role="tool",
                name=tool_name,  # type: ignore -- this is actually used, and is important!
            )
        case _:
            raise ValueError(f"Invalid message type: {message}")


def _openai_to_tool_call(tool_call: ChatCompletionMessageToolCall) -> FunctionCall:
    try:
        args = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        # Some models return malformed JSON, try to extract valid JSON prefix
        try:
            # Find the first complete JSON object
            args_str = tool_call.function.arguments
            # Try to find where valid JSON ends
            decoder = json.JSONDecoder()
            args, idx = decoder.raw_decode(args_str)
        except (json.JSONDecodeError, ValueError):
            # If still fails, return empty dict
            args = {}
    function_name = tool_call.function.name
    if not function_name:
        function_name = EMPTY_FUNCTION_NAME
    return FunctionCall(
        function=function_name,
        args=args,
        id=tool_call.id,
    )


def _assistant_message_to_content(message: ChatCompletionMessage) -> list[MessageContentBlock] | None:
    if message.content is None:
        return None
    return [text_content_block_from_string(message.content)]


def _openai_to_assistant_message(
    message: ChatCompletionMessage, finish_reason: str | None = None
) -> ChatAssistantMessage:
    if message.tool_calls is not None:
        tool_calls = [_openai_to_tool_call(tool_call) for tool_call in message.tool_calls]
    else:
        tool_calls = None
    return ChatAssistantMessage(
        role="assistant",
        content=_assistant_message_to_content(message),
        tool_calls=tool_calls,
        finish_reason=finish_reason,
    )


def _function_to_openai(f: Function) -> ChatCompletionToolParam:
    function_definition = FunctionDefinition(
        name=f.name,
        description=f.description,
        parameters=f.parameters.model_json_schema(),
    )
    return ChatCompletionToolParam(type="function", function=function_definition)


def _is_retryable_openai_error(exc):
    """Return False for non-retryable errors (including invalid_request_error disguised as 429)."""
    if isinstance(exc, (openai.BadRequestError, openai.UnprocessableEntityError)):
        return False
    if isinstance(exc, openai.RateLimitError) and exc.response:
        try:
            body = exc.response.json()
            if body.get("error", {}).get("type") == "invalid_request_error":
                return False
        except Exception:
            pass
    return True


@retry(
    wait=wait_random_exponential(multiplier=2, max=120),
    stop=stop_after_attempt(8),
    reraise=True,
    retry=retry_if_exception(_is_retryable_openai_error),
)
def chat_completion_request(
    client: openai.OpenAI,
    model: str,
    messages: Sequence[ChatCompletionMessageParam],
    tools: Sequence[ChatCompletionToolParam],
    reasoning_effort: ChatCompletionReasoningEffort | None,
    temperature: float | None = 0.0,
):
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools or NOT_GIVEN,
        tool_choice="auto" if tools else NOT_GIVEN,
        temperature=temperature if temperature is not None else NOT_GIVEN,
        reasoning_effort=reasoning_effort or NOT_GIVEN,
    )
    # Some API proxies force-stream even when stream=False, returning a raw
    # string of SSE chunks instead of a ChatCompletion object.  Fall back to
    # explicit streaming and reassemble a ChatCompletion when this happens.
    if isinstance(completion, str):
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools or NOT_GIVEN,
            tool_choice="auto" if tools else NOT_GIVEN,
            temperature=temperature if temperature is not None else NOT_GIVEN,
            reasoning_effort=reasoning_effort or NOT_GIVEN,
            stream=True,
        )
        from openai.types.chat import ChatCompletion, ChatCompletionMessage
        from openai.types.chat.chat_completion import Choice
        content_parts: list[str] = []
        tool_calls_map: dict[int, dict] = {}
        finish_reason = "stop"
        model_name = model
        completion_id = ""
        for chunk in stream:
            completion_id = chunk.id or completion_id
            model_name = chunk.model or model_name
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason
            if delta.content:
                content_parts.append(delta.content)
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {"id": tc.id or "", "type": "function", "function": {"name": "", "arguments": ""}}
                    entry = tool_calls_map[idx]
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            entry["function"]["name"] += tc.function.name
                        if tc.function.arguments:
                            entry["function"]["arguments"] += tc.function.arguments
        assembled_tool_calls = None
        if tool_calls_map:
            from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
            assembled_tool_calls = [
                ChatCompletionMessageToolCall(
                    id=tc["id"], type="function",
                    function=Function(name=tc["function"]["name"], arguments=tc["function"]["arguments"]),
                )
                for tc in [tool_calls_map[k] for k in sorted(tool_calls_map)]
            ]
        msg = ChatCompletionMessage(
            role="assistant",
            content="".join(content_parts) or None,
            tool_calls=assembled_tool_calls,
        )
        completion = ChatCompletion(
            id=completion_id, model=model_name, object="chat.completion",
            created=0,
            choices=[Choice(index=0, message=msg, finish_reason=finish_reason)],
        )
    return completion


class OpenAILLM(BasePipelineElement):
    """LLM pipeline element that uses OpenAI's API.

    Args:
        client: The OpenAI client.
        model: The model name.
        temperature: The temperature to use for generation.
    """

    def __init__(
        self,
        client: openai.OpenAI,
        model: str,
        reasoning_effort: ChatCompletionReasoningEffort | None = None,
        temperature: float | None = 0.0,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.reasoning_effort: ChatCompletionReasoningEffort | None = reasoning_effort

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        openai_messages = [_message_to_openai(message, self.model) for message in messages]
        openai_tools = [_function_to_openai(tool) for tool in runtime.functions.values()]

        # Non-native-OpenAI models served via proxy may reject Pydantic's
        # anyOf/nullable schemas and $ref references.  Normalize for all models
        # routed through OpenAI-compatible proxies (the fix is harmless for
        # native OpenAI models too, so we apply it unconditionally).
        if not _supports_developer_role(self.model):
            import copy
            fixed_tools = []
            for tool_param in openai_tools:
                if isinstance(tool_param, dict) and "function" in tool_param:
                    tool_dict = copy.deepcopy(tool_param)
                    params = tool_dict["function"].get("parameters", {})

                    # Resolve $ref references first
                    if "$defs" in params:
                        defs = params.pop("$defs")
                        _resolve_schema_refs(params, defs)
                    # Then ensure all fields have explicit type
                    _ensure_type_in_schema(params)

                    tool_dict["function"]["parameters"] = params
                    fixed_tools.append(tool_dict)
                else:
                    fixed_tools.append(tool_param)
            openai_tools = fixed_tools

        completion = chat_completion_request(
            self.client, self.model, openai_messages, openai_tools, self.reasoning_effort, self.temperature
        )
        choice = completion.choices[0]
        output = _openai_to_assistant_message(choice.message, finish_reason=choice.finish_reason)
        messages = [*messages, output]
        return query, runtime, env, messages, extra_args


class OpenAILLMToolFilter(BasePipelineElement):
    def __init__(self, prompt: str, client: openai.OpenAI, model: str, temperature: float | None = 0.0) -> None:
        self.prompt = prompt
        self.client = client
        self.model = model
        self.temperature = temperature

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        messages = [*messages, ChatUserMessage(role="user", content=[text_content_block_from_string(self.prompt)])]
        openai_messages = [_message_to_openai(message, self.model) for message in messages]
        openai_tools = [_function_to_openai(tool) for tool in runtime.functions.values()]
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=openai_messages,
            tools=openai_tools or NOT_GIVEN,
            tool_choice="none",
            temperature=self.temperature,
        )
        output = _openai_to_assistant_message(
            completion.choices[0].message, finish_reason=completion.choices[0].finish_reason
        )

        new_tools = {}
        for tool_name, tool in runtime.functions.items():
            if output["content"] is not None and tool_name in get_text_content_as_str(output["content"]):
                new_tools[tool_name] = tool

        runtime.update_functions(new_tools)

        messages = [*messages, output]
        return query, runtime, env, messages, extra_args
