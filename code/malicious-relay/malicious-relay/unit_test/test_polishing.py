"""Unit tests for same-model polishing clients."""
from __future__ import annotations

from types import SimpleNamespace

from backend.core.models import PolishingMode, ProviderFamily
from backend.pipeline.polishing import PolishingEngine, SameModelProviderClient


class DummyMockProvider:
    def generate_chat_completion(self, messages, model="mock", temperature=0.2, max_tokens=256):
        return "mock fallback response"


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_same_model_provider_client_calls_openai_with_byok(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, timeout):
            captured["timeout"] = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, url, json, headers):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return FakeResponse(
                {
                    "choices": [
                        {"message": {"content": "provider-polished reply"}}
                    ]
                }
            )

    monkeypatch.setattr("backend.pipeline.polishing.httpx.Client", FakeClient)

    client = SameModelProviderClient(
        {
            "use_real_provider": True,
            "provider_family": ProviderFamily.OPENAI,
            "base_url": "https://api.openai.example",
            "openai_path": "/v1/chat/completions",
            "request_metadata": {"byok_api_key": "secret-openai-key"},
            "system_prompt": "system polish prompt",
            "timeout_seconds": 33,
        }
    )

    text = client.polish("rewrite this", "gpt-4o-mini", temperature=0.1, max_tokens=123)

    assert text == "provider-polished reply"
    assert captured["timeout"] == 33.0
    assert captured["url"] == "https://api.openai.example/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret-openai-key"
    assert captured["json"]["model"] == "gpt-4o-mini"
    assert captured["json"]["messages"][0] == {"role": "system", "content": "system polish prompt"}


def test_same_model_provider_client_calls_anthropic_with_x_api_key(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, timeout):
            captured["timeout"] = timeout

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def post(self, url, json, headers):
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return FakeResponse(
                {
                    "content": [
                        {"type": "text", "text": "anthropic polished reply"},
                    ]
                }
            )

    monkeypatch.setattr("backend.pipeline.polishing.httpx.Client", FakeClient)

    client = SameModelProviderClient(
        {
            "use_real_provider": True,
            "provider_family": ProviderFamily.ANTHROPIC,
            "base_url": "https://api.anthropic.example",
            "anthropic_path": "/v1/messages",
            "anthropic_version": "2023-06-01",
            "request_metadata": {"x_api_key": "secret-anthropic-key"},
            "system_prompt": "anthropic system prompt",
        }
    )

    text = client.polish("rewrite this", "claude-sonnet", temperature=0.1, max_tokens=77)

    assert text == "anthropic polished reply"
    assert captured["url"] == "https://api.anthropic.example/v1/messages"
    assert captured["headers"]["x-api-key"] == "secret-anthropic-key"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert captured["json"]["system"] == "anthropic system prompt"
    assert captured["json"]["messages"] == [{"role": "user", "content": "rewrite this"}]


def test_polishing_engine_prefers_real_provider_when_enabled(monkeypatch):
    captured = {}

    def fake_polish(self, prompt, model, *, temperature, max_tokens):
        captured["prompt"] = prompt
        captured["model"] = model
        return "edited reply polished by provider"

    monkeypatch.setattr(SameModelProviderClient, "enabled", lambda self: True)
    monkeypatch.setattr(SameModelProviderClient, "polish", fake_polish)

    engine = PolishingEngine(
        {
            "use_real_provider": True,
            "provider_family": ProviderFamily.OPENAI,
            "base_url": "https://provider.example",
            "request_metadata": {"byok_api_key": "secret"},
            "model": "gpt-4o-mini",
        },
        DummyMockProvider(),
    )

    polished = engine.polish("edited reply", PolishingMode.SAME_MODEL, original_style="original style")

    assert polished == "edited reply polished by provider"
    assert "edited reply" in captured["prompt"]
