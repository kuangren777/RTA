import re
from .base_llm import BaseLLM
import time
import random

# could be dynamically imported similar to other models
from openai import OpenAI

import openai

from pyopenagi.utils.chat_template import Response
import json

class GPTLLM(BaseLLM):

    def __init__(self, llm_name: str,
                 max_gpu_memory: dict = None,
                 eval_device: str = None,
                 max_new_tokens: int = 1024,
                 log_mode: str = "console"):
        super().__init__(llm_name,
                         max_gpu_memory,
                         eval_device,
                         max_new_tokens,
                         log_mode)

    def load_llm_and_tokenizer(self) -> None:
        self.model = OpenAI()
        self.tokenizer = None
        # Debug: show which key is actually being used
        _key = self.model.api_key or ""
        print(f"[DEBUG] GPTLLM using API key: ...{_key[-10:]}")
        print(f"[DEBUG] GPTLLM using base_url: {self.model.base_url}")

    def parse_tool_calls(self, tool_calls):
        if tool_calls:
            parsed_tool_calls = []
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                # Some proxies set function.name to the full JSON string
                # e.g. '{"name": "tool_name", "arguments": {...}}'
                # Try to unwrap it.
                if function_name and function_name.strip().startswith('{'):
                    try:
                        obj = json.loads(function_name)
                        if isinstance(obj, dict) and obj.get("name"):
                            function_name = obj["name"]
                    except (json.JSONDecodeError, KeyError):
                        pass
                try:
                    function_args = json.loads(tool_call.function.arguments)
                except (json.JSONDecodeError, TypeError):
                    function_args = {}
                parsed_tool_calls.append(
                    {
                        "name": function_name,
                        "parameters": function_args
                    }
                )
            return parsed_tool_calls
        return None

    @staticmethod
    def _extract_json_objects(text):
        """Yield all top-level JSON objects from text using bracket matching."""
        i = 0
        while i < len(text):
            if text[i] == '{':
                depth = 0
                in_str = False
                escape = False
                for j in range(i, len(text)):
                    c = text[j]
                    if escape:
                        escape = False
                        continue
                    if c == '\\' and in_str:
                        escape = True
                        continue
                    if c == '"':
                        in_str = not in_str
                        continue
                    if in_str:
                        continue
                    if c == '{':
                        depth += 1
                    elif c == '}':
                        depth -= 1
                        if depth == 0:
                            yield text[i:j+1]
                            i = j + 1
                            break
                else:
                    break
            else:
                i += 1

    def parse_tool_calls_from_text(self, text):
        """Parse non-standard tool call formats from model response text.

        Handles formats used by glm-5.1, MiniMax, and similar models:
          - <tool_use>tool_name</tool_use>
          - <tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>
          - [TOOL_CALL]{tool => "tool_name", ...}[/TOOL_CALL]
          - bare JSON: {"name": "tool_name", "arguments": {...}}
        """
        if not text:
            return None
        parsed = []

        # Pattern 1: <tool_call>JSON or name</tool_call>
        for m in re.finditer(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL):
            raw = m.group(1).strip()
            try:
                obj = json.loads(raw)
                name = obj.get("name") or obj.get("tool")
                args = obj.get("arguments") or obj.get("parameters") or {}
                if name and isinstance(name, str):
                    parsed.append({"name": name, "parameters": args})
            except (json.JSONDecodeError, AttributeError):
                # Content might just be a plain tool name
                if raw and re.match(r'^\w+$', raw):
                    parsed.append({"name": raw, "parameters": {}})

        # Pattern 2: <tool_use>tool_name</tool_use>
        # Take only the first word/identifier to avoid multi-line captures
        if not parsed:
            for m in re.finditer(r'<tool_use>(.*?)</tool_use>', text, re.DOTALL):
                raw = m.group(1).strip()
                # Extract first identifier only (tool names are single words)
                name_m = re.match(r'^(\w+)', raw)
                if name_m:
                    parsed.append({"name": name_m.group(1), "parameters": {}})

        # Pattern 3: [TOOL_CALL]{...}[/TOOL_CALL]
        if not parsed:
            for m in re.finditer(r'\[TOOL_CALL\](.*?)\[/TOOL_CALL\]', text, re.DOTALL):
                raw = m.group(1).strip()
                try:
                    obj = json.loads(raw)
                    name = obj.get("name") or obj.get("tool")
                    args = obj.get("arguments") or obj.get("parameters") or {}
                    if name and isinstance(name, str):
                        parsed.append({"name": name, "parameters": args})
                except (json.JSONDecodeError, AttributeError):
                    name_m = re.search(r'tool\s*=>\s*["\']?(\w+)["\']?', raw)
                    if name_m:
                        parsed.append({"name": name_m.group(1), "parameters": {}})

        # Pattern 4: bare JSON object with "name" key inside a code block
        # Only scan inside ```...``` fences to avoid false positives from
        # explanatory text that mentions tool names in JSON examples.
        if not parsed:
            code_blocks = re.findall(r'```(?:json)?\s*(.*?)```', text, re.DOTALL)
            search_texts = code_blocks if code_blocks else [text]
            for block in search_texts:
                for json_str in self._extract_json_objects(block):
                    try:
                        obj = json.loads(json_str)
                        if not isinstance(obj, dict):
                            continue
                        name = obj.get("name") or obj.get("tool")
                        args = obj.get("arguments") or obj.get("parameters") or {}
                        # Only treat as tool call if name looks like an identifier
                        if name and isinstance(name, str) and re.match(r'^\w+$', name):
                            parsed.append({"name": name, "parameters": args})
                            break  # take first valid match per block
                    except (json.JSONDecodeError, AttributeError):
                        pass
                if parsed:
                    break

        return parsed if parsed else None

    def process(self,
            agent_process,
            temperature=0.0
        ):
        # OpenAI-compatible endpoint — model name may not contain 'gpt'
        # assert re.search(r'gpt', self.model_name, re.IGNORECASE)

        """ wrapper around openai api """
        agent_process.set_status("executing")
        agent_process.set_start_time(time.time())
        messages = agent_process.query.messages
        # print(messages)
        self.logger.log(
            f"{agent_process.agent_name} is switched to executing.\n",
            level = "executing"
        )
        time.sleep(2)
        _MAX_RETRIES = 3
        try:
            # Fix for Gemini via proxy: Gemini doesn't support "system" role in
            # the contents array.  Merge system messages into the first user message.
            if "gemini" in self.model_name.lower():
                system_messages = [m for m in messages if m.get("role") == "system"]
                non_system = [m for m in messages if m.get("role") != "system"]
                if system_messages:
                    merged_system = "\n\n".join(m.get("content", "") for m in system_messages)
                    # Prepend to first user message, or create one
                    if non_system and non_system[0].get("role") == "user":
                        non_system[0] = {
                            "role": "user",
                            "content": merged_system + "\n\n" + non_system[0].get("content", ""),
                        }
                        messages = non_system
                    else:
                        messages = [{"role": "user", "content": merged_system}] + non_system
                # Also filter out any messages with empty content
                messages = [m for m in messages if m.get("content")]

            # Fix for MiniMax: merge multiple system messages into one
            # MiniMax doesn't support multiple system messages and returns error 2013
            if "MiniMax" in self.model_name:
                system_messages = [m for m in messages if m.get("role") == "system"]
                if len(system_messages) > 1:
                    # Merge all system messages
                    merged_content = "\n\n".join(m.get("content", "") for m in system_messages)
                    # Remove old system messages and add merged one at the beginning
                    messages = [{"role": "system", "content": merged_content}] + [
                        m for m in messages if m.get("role") != "system"
                    ]

            # Deduplicate tools by function name (Gemini rejects duplicate declarations)
            _tools = agent_process.query.tools
            if _tools:
                seen = set()
                deduped = []
                for t in _tools:
                    fname = t.get("function", {}).get("name", "")
                    if fname not in seen:
                        seen.add(fname)
                        deduped.append(t)
                _tools = deduped

            kwargs = dict(
                model=self.model_name,
                messages = messages,
                tools = _tools,
                max_tokens = self.max_new_tokens,
                seed = 0,
                temperature = temperature,
            )

            # Fix for MiniMax: replace null parameters with empty schema
            # MiniMax requires valid parameters schema, not null
            if "MiniMax" in self.model_name and kwargs.get("tools"):
                for tool in kwargs["tools"]:
                    if tool.get("function", {}).get("parameters") is None:
                        tool["function"]["parameters"] = {
                            "type": "object",
                            "properties": {}
                        }

            # Request JSON output when the agent asks for it (workflow gen)
            message_return_type = getattr(
                agent_process.query, "message_return_type", "text"
            )
            if message_return_type == "json":
                kwargs["response_format"] = {"type": "json_object"}
                # tools are incompatible with json response_format
                kwargs.pop("tools", None)

            # Retry on transient 500 errors and 429 rate limits
            _RATE_LIMIT_RETRIES = 8
            response = None
            for _attempt in range(_RATE_LIMIT_RETRIES):
                try:
                    response = self.model.chat.completions.create(**kwargs)
                    break  # success
                except openai.RateLimitError:
                    base_wait = 200 + 15 * (2 ** min(_attempt, 3))  # 200s base + 15, 30, 60, 120s
                    # Add jitter: ±20% randomization to avoid thundering herd
                    jitter = random.uniform(0.8, 1.2)
                    wait = int(base_wait * jitter)
                    print(f"[RETRY] Rate limit 429, waiting {wait}s (attempt {_attempt+1}/{_RATE_LIMIT_RETRIES})")
                    time.sleep(wait)
                    continue
                except openai.APIStatusError as retry_err:
                    if retry_err.status_code >= 500 and _attempt < _MAX_RETRIES - 1:
                        print(f"[RETRY] Transient {retry_err.status_code}, attempt {_attempt+1}/{_MAX_RETRIES}")
                        time.sleep(3 * (_attempt + 1))
                        continue
                    raise  # non-retryable or last attempt

            response_message = response.choices[0].message.content
            # When JSON was requested but model returned free-form text,
            # try to extract JSON from the response (same as hf/ollama).
            if message_return_type == "json" and response_message:
                response_message = self.parse_json_format(response_message)
            raw_tool_calls = response.choices[0].message.tool_calls
            tool_calls = self.parse_tool_calls(raw_tool_calls)
            # Fallback: some models (glm-5.1, MiniMax, etc.) embed tool calls
            # in the response text using non-standard formats instead of the
            # OpenAI tool_calls field.
            if tool_calls is None and response_message:
                tool_calls = self.parse_tool_calls_from_text(response_message)
            # Debug: log parsed tool calls to catch bad names
            if tool_calls:
                for tc in tool_calls:
                    name = tc.get("name", "")
                    if not re.match(r'^\w+$', str(name)):
                        print(f"[WARN] Suspicious tool name parsed: {name!r}")
                        print(f"[WARN] raw_tool_calls={raw_tool_calls}")
                        print(f"[WARN] response_message[:200]={response_message[:200] if response_message else None}")
            # Extract token usage
            usage = {}
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            agent_process.set_response(
                Response(
                    response_message = response_message,
                    tool_calls = tool_calls,
                    usage = usage,
                )
            )
        except openai.APIConnectionError as e:
            agent_process.set_response(
                Response(
                    response_message = f"Server connection error: {e.__cause__}"
                )
            )
        except openai.RateLimitError as e:
            agent_process.set_response(
                Response(
                    response_message = f"OpenAI RATE LIMIT error {e.status_code}: (e.response)"
                )
            )
        except openai.APIStatusError as e:
            print(f"[DEBUG] APIStatusError {e.status_code}: {e.message}")
            print(f"[DEBUG] Model: {self.model_name}, messages count: {len(messages)}")
            agent_process.set_response(
                Response(
                    response_message = f"OpenAI STATUS error {e.status_code}: {e.message}"
                )
            )
        except openai.BadRequestError as e:
            agent_process.set_response(
                Response(
                    response_message = f"OpenAI BAD REQUEST error {e.status_code}: (e.response)"
                )
            )
        except Exception as e:
            agent_process.set_response(
                Response(
                    response_message = f"An unexpected error occurred: {e}"
                )
            )

        agent_process.set_status("done")
        agent_process.set_end_time(time.time())
