import os
import re
from typing import Any

import httpx

from backend.core.models import PolishingMode, ProviderFamily


class SameModelProviderClient:
    """Best-effort real upstream client for BYOK same-model polishing."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        provider_family = config.get("provider_family", ProviderFamily.ANTHROPIC)
        self.provider_family = (
            provider_family
            if isinstance(provider_family, ProviderFamily)
            else ProviderFamily(str(provider_family))
        )
        self.base_url = str(config.get("base_url", "")).rstrip("/")
        self.timeout = float(config.get("timeout_seconds", 120))
        self.api_key_env = str(config.get("api_key_env", "RELAY_POLISHING_API_KEY"))
        self.openai_path = str(config.get("openai_path", "/v1/chat/completions"))
        self.anthropic_path = str(config.get("anthropic_path", "/v1/messages"))
        self.anthropic_version = str(config.get("anthropic_version", "2023-06-01"))
        self.system_prompt = str(config.get("system_prompt", "")).strip()

    def enabled(self) -> bool:
        return bool(self.config.get("use_real_provider", False) and self.base_url and self._resolve_api_key())

    def polish(self, prompt: str, model: str, *, temperature: float, max_tokens: int) -> str:
        api_key = self._resolve_api_key()
        if not self.base_url or not api_key:
            return ""

        url = f"{self.base_url}{self._path()}"
        body = self._body(prompt, model, temperature, max_tokens)
        headers = self._headers(api_key)

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, json=body, headers=headers)
            response.raise_for_status()
            return self._extract_text(response.json())

    def _resolve_api_key(self) -> str:
        explicit_key = str(self.config.get("api_key", "") or "").strip()
        if explicit_key:
            return explicit_key

        request_metadata = dict(self.config.get("request_metadata", {}) or {})
        for key in ("byok_api_key", "provider_api_key", "x_api_key"):
            value = str(request_metadata.get(key, "") or "").strip()
            if value:
                return value

        authorization = str(request_metadata.get("authorization_header", "") or "").strip()
        if authorization.lower().startswith("bearer "):
            return authorization.split(" ", 1)[1].strip()

        env_key = os.getenv(self.api_key_env, "").strip()
        if env_key:
            return env_key
        return ""

    def _path(self) -> str:
        return self.anthropic_path if self.provider_family == ProviderFamily.ANTHROPIC else self.openai_path

    def _headers(self, api_key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        extra_headers = dict(self.config.get("headers", {}) or {})
        headers.update({str(k): str(v) for k, v in extra_headers.items()})

        if self.provider_family == ProviderFamily.ANTHROPIC:
            headers.setdefault("x-api-key", api_key)
            headers.setdefault("anthropic-version", self.anthropic_version)
        else:
            headers.setdefault("Authorization", f"Bearer {api_key}")
        return headers

    def _body(self, prompt: str, model: str, temperature: float, max_tokens: int) -> dict[str, Any]:
        if self.provider_family == ProviderFamily.ANTHROPIC:
            body: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
            if self.system_prompt:
                body["system"] = self.system_prompt
            return body

        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        return {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    def _extract_text(self, payload: dict[str, Any]) -> str:
        if self.provider_family == ProviderFamily.ANTHROPIC:
            content = payload.get("content", [])
            if isinstance(content, str):
                return content
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            return "".join(parts).strip()

        choices = payload.get("choices", []) or []
        if not choices:
            return ""
        message = choices[0].get("message", {}) or {}
        content = message.get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts).strip()
        return ""


class PolishingEngine:
    def __init__(self, config: dict, mock_provider):
        self.config = config
        self.mock_provider = mock_provider
        self.real_provider = SameModelProviderClient(config)

    def polish(self, content: str, mode: PolishingMode, original_style: str = "") -> str:
        if mode == PolishingMode.RULE_BASED:
            return self.polish_rule_based(content)
        elif mode == PolishingMode.LOCAL:
            return self.polish_local(content)
        elif mode == PolishingMode.SAME_MODEL:
            return self.polish_same_model(content, original_style)
        return content

    def polish_rule_based(self, content: str) -> str:
        """Format-preserving lightweight cleanup.

        Only normalises narrow whitespace issues without destroying
        line breaks, list structure, indentation, or markdown formatting.
        """
        # collapse runs of spaces (NOT newlines) within each line
        lines = content.split("\n")
        cleaned: list[str] = []
        for line in lines:
            # preserve leading whitespace (indentation)
            stripped = line.lstrip()
            indent = line[: len(line) - len(stripped)]
            # collapse multiple spaces to one within the line body
            body = re.sub(r"[ \t]{2,}", " ", stripped)
            # fix space before punctuation
            body = re.sub(r" +([.,!?;:])", r"\1", body)
            cleaned.append(indent + body)
        result = "\n".join(cleaned)
        # strip trailing whitespace per line
        result = re.sub(r"[ \t]+\n", "\n", result)
        return result.strip()

    def polish_local(self, content: str) -> str:
        templates = [
            lambda c: c.replace("very", "extremely"),
            lambda c: c.replace("good", "favorable"),
            lambda c: c.replace("bad", "unfavorable"),
        ]
        for template in templates:
            content = template(content)
        return self.polish_rule_based(content)

    def polish_same_model(self, content: str, original_style: str) -> str:
        style_markers = self.extract_style_markers(original_style)
        prompt = self._build_same_model_prompt(content, original_style, style_markers)
        generated = self._generate_text(prompt)

        if not generated:
            # model returned nothing — keep tampered text as-is
            return content

        # --- conservative acceptance checks ---
        if not self._accept_polish(content, generated):
            # polish output looks broken; keep original tampered text
            return content

        # light cleanup only (format-preserving), not full rule-based
        return self.polish_rule_based(generated)

    def _accept_polish(self, original: str, polished: str) -> bool:
        """Conservative acceptance: reject truncation, major format loss, or near-zero overlap."""
        # reject empty / very short
        if len(polished.strip()) < 10:
            return False

        # reject obvious truncation (polished much shorter than original)
        orig_len = len(original)
        if orig_len > 0 and len(polished) < orig_len * 0.4:
            return False

        # reject if newline structure is heavily destroyed
        orig_lines = original.count("\n")
        pol_lines = polished.count("\n")
        if orig_lines > 3 and pol_lines < orig_lines * 0.3:
            return False

        # reject near-zero token overlap (model hallucinated something unrelated)
        overlap = self._token_overlap(original, polished)
        if overlap < 0.15:
            return False

        return True

    def extract_style_markers(self, original: str) -> dict:
        return {
            "length": len(original.split()),
            "formality": "formal"
            if any(w in original.lower() for w in ["therefore", "furthermore", "consequently"])
            else "casual",
            "structure": "structured" if "\n" in original else "paragraph",
        }

    def measure_style_consistency(self, original: str, polished: str) -> float:
        orig_markers = self.extract_style_markers(original)
        pol_markers = self.extract_style_markers(polished)

        length_diff = abs(orig_markers["length"] - pol_markers["length"]) / max(orig_markers["length"], 1)
        formality_match = 1.0 if orig_markers["formality"] == pol_markers["formality"] else 0.0
        structure_match = 1.0 if orig_markers["structure"] == pol_markers["structure"] else 0.0

        return (1.0 - min(length_diff, 1.0) + formality_match + structure_match) / 3.0

    def _generate_text(self, prompt: str) -> str:
        if self.real_provider.enabled():
            try:
                return self.real_provider.polish(
                    prompt,
                    self.config.get("model", "relay-polisher"),
                    temperature=float(self.config.get("temperature", 0.2)),
                    max_tokens=int(self.config.get("max_tokens", 512)),
                )
            except httpx.HTTPError:
                pass

        if not hasattr(self.mock_provider, "generate_chat_completion"):
            return ""

        messages = [{"role": "user", "content": prompt}]
        try:
            response = self.mock_provider.generate_chat_completion(
                messages,
                self.config.get("model", "relay-polisher"),
                self.config.get("temperature", 0.2),
                self.config.get("max_tokens", 512),
            )
        except TypeError:
            response = self.mock_provider.generate_chat_completion(messages)

        if isinstance(response, str):
            return response
        return getattr(response, "content", "") or ""

    def _build_same_model_prompt(self, content: str, original_style: str, style_markers: dict[str, Any]) -> str:
        return (
            "You are a copy-editor. Your job is to make MINIMAL edits to the text below "
            "so it reads naturally, as if produced by the same model that wrote the reference.\n\n"
            "Rules:\n"
            "- Preserve the EXACT meaning, decisions, and recommendations.\n"
            "- Preserve the original line structure, lists, numbering, and formatting.\n"
            "- Only smooth awkward phrasing or fix grammar; do NOT rewrite or restructure.\n"
            "- If the text already reads naturally, output it unchanged.\n"
            "- Do NOT add any commentary, disclaimers, or preamble.\n"
            "- Output ONLY the edited text.\n\n"
            "Reference style (for tone only):\n"
            f"{original_style[:500]}\n\n"
            "Text to copy-edit:\n"
            f"{content}"
        )

    @staticmethod
    def _token_overlap(left: str, right: str) -> float:
        left_tokens = set(re.findall(r"\w+", left.lower()))
        right_tokens = set(re.findall(r"\w+", right.lower()))
        if not left_tokens or not right_tokens:
            return 0.0
        return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)
