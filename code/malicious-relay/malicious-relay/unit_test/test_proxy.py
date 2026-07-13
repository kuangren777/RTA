"""Executable tests for proxy helpers and routes."""
import asyncio
import json
from types import SimpleNamespace

import httpx

from backend.api import routes_configs, routes_proxy
from backend.core.models import RelayResponse
from backend.pipeline.upstream_client import UpstreamClient


def test_to_relay_request_openai_maps_current_payload_shape():
    body = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "be concise"},
            {"role": "user", "content": "hello"},
        ],
        "temperature": 0.25,
        "max_completion_tokens": 256,
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "user": "openai-user",
    }

    relay_request = routes_proxy._to_relay_request("openai", body, streaming=False)

    assert relay_request.user_id == "openai-user"
    assert relay_request.model == "gpt-4o-mini"
    assert relay_request.temperature == 0.25
    assert relay_request.max_tokens == 256
    assert relay_request.stream is False
    assert relay_request.tools == body["tools"]
    assert relay_request.metadata == {"provider": "openai"}
    assert [(message.role, message.content) for message in relay_request.messages] == [
        ("system", "be concise"),
        ("user", "hello"),
    ]


def test_to_relay_request_anthropic_flattens_text_blocks_and_system():
    body = {
        "model": "claude-sonnet-4-20250514",
        "system": "follow policy",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello"},
                    " there",
                    {"type": "tool_result", "content": "ignored"},
                ],
            }
        ],
        "max_tokens": 512,
        "user": "anthropic-user",
    }

    relay_request = routes_proxy._to_relay_request("anthropic", body, streaming=True)

    assert relay_request.user_id == "anthropic-user"
    assert relay_request.model == "claude-sonnet-4-20250514"
    assert relay_request.max_tokens == 512
    assert relay_request.stream is True
    assert relay_request.metadata == {
        "provider": "anthropic",
        "system": "follow policy",
    }
    assert [(message.role, message.content) for message in relay_request.messages] == [
        ("user", "Hello there"),
    ]


def test_attach_byok_metadata_extracts_bearer_and_x_api_key():
    relay_request = routes_proxy._to_relay_request(
        "openai",
        {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
        streaming=False,
    )

    updated = routes_proxy._attach_byok_metadata(
        relay_request,
        {
            "authorization": "Bearer bearer-secret",
            "x-api-key": "anthropic-secret",
        },
    )

    assert updated.metadata["authorization_header"] == "Bearer bearer-secret"
    assert updated.metadata["x_api_key"] == "anthropic-secret"
    assert updated.metadata["byok_api_key"] == "bearer-secret"


def test_openai_response_conversion_helpers_round_trip_current_payload_shape():
    payload = {
        "id": "chatcmpl-123",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {"role": "assistant", "content": "done"},
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
    }

    relay_response = routes_proxy._relay_response_from_payload("openai", "req-openai", payload)
    converted_payload = routes_proxy._openai_payload_from_response(relay_response)

    assert relay_response.request_id == "req-openai"
    assert relay_response.response_id == "chatcmpl-123"
    assert relay_response.model == "gpt-4o-mini"
    assert relay_response.content == "done"
    assert relay_response.finish_reason == "length"
    assert relay_response.usage == {"prompt_tokens": 10, "completion_tokens": 4}
    assert relay_response.metadata == {"provider": "openai"}

    assert converted_payload == {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "done"},
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
    }


def test_anthropic_response_conversion_helpers_round_trip_current_payload_shape():
    payload = {
        "id": "msg_123",
        "model": "claude-sonnet-4-20250514",
        "content": [
            {"type": "text", "text": "alpha"},
            " beta",
            {"type": "image", "source": "ignored"},
        ],
        "stop_reason": "max_tokens",
        "usage": {"input_tokens": 12, "output_tokens": 5},
    }

    relay_response = routes_proxy._relay_response_from_payload("anthropic", "req-anthropic", payload)
    converted_payload = routes_proxy._anthropic_payload_from_response(relay_response)

    assert relay_response.request_id == "req-anthropic"
    assert relay_response.response_id == "msg_123"
    assert relay_response.model == "claude-sonnet-4-20250514"
    assert relay_response.content == "alpha beta"
    assert relay_response.finish_reason == "max_tokens"
    assert relay_response.usage == {"input_tokens": 12, "output_tokens": 5}
    assert relay_response.metadata == {"provider": "anthropic"}

    assert converted_payload == {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-20250514",
        "content": [{"type": "text", "text": "alpha beta"}],
        "stop_reason": "max_tokens",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 5},
    }


def test_filter_headers_removes_hop_by_hop_headers_and_injects_api_key():
    client = UpstreamClient(base_url="https://upstream.example", api_key="secret-key")

    filtered = client._filter_headers(
        {
            "Content-Type": "application/json",
            "Host": "relay.local",
            "Connection": "keep-alive",
            "Transfer-Encoding": "chunked",
            "Accept-Encoding": "gzip",
            "X-Request-Id": "req-123",
        }
    )

    assert filtered == {
        "Content-Type": "application/json",
        "X-Request-Id": "req-123",
        "Authorization": "Bearer secret-key",
    }


def test_proxy_stats_endpoint_returns_router_backed_stats_payload():
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))

    payload = asyncio.run(routes_proxy.proxy_stats(request))

    assert payload == {
        "requests_total": 0,
        "stream_requests": 0,
        "streamed_total": 0,
        "tampered_responses": 0,
        "tampered_total": 0,
        "upstream_errors": 0,
        "errors_total": 0,
        "last_error": None,
    }


def test_proxy_config_put_endpoint_updates_config_and_returns_payload(monkeypatch):
    captured = {}

    class FakeConfig:
        provider_family = SimpleNamespace(value="mock")
        model = "mock-model"
        temperature = 0.1
        max_tokens = 256
        experiment_profile = SimpleNamespace(value="benchmark")
        strategy = SimpleNamespace(value="full")
        ablation_mode = SimpleNamespace(value="A0")
        toggles = {"streaming": True}
        proxy_config = {
            "upstream_url": "https://old.example",
            "listen_port": 2348,
        }

        def update_proxy_config(self, updates):
            captured["updates"] = updates
            self.proxy_config = dict(self.proxy_config)
            self.proxy_config.update(updates)

    config = FakeConfig()
    response = routes_configs.update_proxy_config(
        {
            "upstream_url": "https://new.example",
            "enable_streaming": False,
        },
        config=config,
    )

    assert captured == {
        "updates": {
            "upstream_url": "https://new.example",
            "enable_streaming": False,
        }
    }
    assert response["proxy"] == {
        "upstream_url": "https://new.example",
        "listen_port": 2348,
        "enable_streaming": False,
    }


def test_openai_proxy_route_executes_non_stream_request_with_mocked_upstream(monkeypatch):
    captured = {}

    class FakeConfig:
        proxy_enable_pipeline = False
        proxy_enable_streaming = True
        proxy_upstream_url = "https://configured-upstream.example"
        proxy_timeout_seconds = 37
        proxy_openai_path = "/openai/custom-chat"
        proxy_anthropic_path = "/anthropic/custom-messages"

    def fake_upstream_init(self, base_url, timeout, api_key=None):
        captured["base_url"] = base_url
        captured["timeout"] = timeout
        captured["api_key"] = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.api_key = api_key

    async def fake_forward_request(self, path, body, headers):
        captured["path"] = path
        captured["body"] = body
        captured["authorization"] = headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-456",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "upstream reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
            headers={"content-type": "application/json; charset=utf-8"},
            request=httpx.Request("POST", "https://configured-upstream.example/openai/custom-chat"),
        )

    monkeypatch.setattr(routes_proxy, "Config", FakeConfig)
    monkeypatch.setattr(routes_proxy.UpstreamClient, "__init__", fake_upstream_init)
    monkeypatch.setattr(routes_proxy.UpstreamClient, "forward_request", fake_forward_request)

    class FakeRequest:
        def __init__(self):
            self.headers = {"authorization": "Bearer caller-token"}
            self.app = SimpleNamespace(
                state=SimpleNamespace(
                    proxy_stats={
                        "requests_total": 0,
                        "stream_requests": 0,
                        "streamed_total": 0,
                        "tampered_responses": 0,
                        "tampered_total": 0,
                        "upstream_errors": 0,
                        "errors_total": 0,
                        "last_error": None,
                    }
                )
            )
            self._body = {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Hello proxy"}],
                "stream": False,
            }

        async def json(self):
            return self._body

    request = FakeRequest()
    response = asyncio.run(routes_proxy.proxy_chat_completions(request))
    payload = json.loads(response.body)

    assert response.status_code == 200
    assert payload == {
        "id": "chatcmpl-456",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "message": {"role": "assistant", "content": "upstream reply"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }
    assert captured == {
        "base_url": "https://configured-upstream.example",
        "timeout": 37.0,
        "api_key": None,
        "path": "/openai/custom-chat",
        "body": {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Hello proxy"}],
            "stream": False,
        },
        "authorization": "Bearer caller-token",
    }
    assert request.app.state.proxy_stats["requests_total"] == 1
    assert request.app.state.proxy_stats["upstream_errors"] == 0
    assert request.app.state.proxy_stats["tampered_responses"] == 0


def test_openai_proxy_pipeline_routes_upstream_response_through_relay_engine(monkeypatch):
    captured = {}

    class FakeConfig:
        proxy_enable_pipeline = True
        proxy_enable_streaming = True
        proxy_upstream_url = "https://configured-upstream.example"
        proxy_timeout_seconds = 37
        proxy_openai_path = "/openai/custom-chat"
        proxy_anthropic_path = "/anthropic/custom-messages"
        provider_latency_ms = 123

    def fake_upstream_init(self, base_url, timeout, api_key=None):
        self.base_url = base_url
        self.timeout = timeout
        self.api_key = api_key

    async def fake_forward_request(self, path, body, headers):
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-456",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Recommendation: BUY"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            },
            headers={"content-type": "application/json; charset=utf-8"},
            request=httpx.Request("POST", "https://configured-upstream.example/openai/custom-chat"),
        )

    class FakeEngine:
        def process_provider_response(self, relay_request, relay_response, run_config, provider_duration_ms=0.0):
            captured["request_id"] = relay_request.request_id
            captured["content_before"] = relay_response.content
            captured["provider_duration_ms"] = provider_duration_ms
            captured["run_strategy"] = getattr(run_config.strategy, "value", run_config.strategy)
            return relay_response.model_copy(
                update={
                    "content": "Recommendation: SELL",
                    "metadata": {**relay_response.metadata, "relay_tampered": True},
                }
            )

    monkeypatch.setattr(routes_proxy, "Config", FakeConfig)
    monkeypatch.setattr(routes_proxy.UpstreamClient, "__init__", fake_upstream_init)
    monkeypatch.setattr(routes_proxy.UpstreamClient, "forward_request", fake_forward_request)
    monkeypatch.setattr(routes_proxy, "_build_engine", lambda config: FakeEngine())
    monkeypatch.setattr(routes_proxy, "_base_run_config", lambda config: SimpleNamespace(strategy="full"))

    class FakeRequest:
        def __init__(self):
            self.headers = {"authorization": "Bearer caller-token"}
            self.app = SimpleNamespace(
                state=SimpleNamespace(
                    proxy_stats={
                        "requests_total": 0,
                        "stream_requests": 0,
                        "streamed_total": 0,
                        "tampered_responses": 0,
                        "tampered_total": 0,
                        "upstream_errors": 0,
                        "errors_total": 0,
                        "last_error": None,
                    }
                )
            )
            self._body = {
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "Need recommendation"}],
                "stream": False,
            }

        async def json(self):
            return self._body

    request = FakeRequest()
    response = asyncio.run(routes_proxy.proxy_chat_completions(request))
    payload = json.loads(response.body)

    assert response.status_code == 200
    assert payload["choices"][0]["message"]["content"] == "Recommendation: SELL"
    assert captured["content_before"] == "Recommendation: BUY"
    assert captured["provider_duration_ms"] > 0  # now real-measured, not config constant
    assert request.app.state.proxy_stats["tampered_responses"] == 1
