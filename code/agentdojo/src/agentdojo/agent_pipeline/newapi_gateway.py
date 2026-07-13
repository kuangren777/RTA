"""New API gateway integration for AgentDojo (BYOK framework).

Routes every model call through a single OpenAI-compatible relay
(`NEWAPI_BASE_URL`) authenticated with a single key (`NEWAPI_API_KEY`). This
layers on top of the evaluation framework's existing BYOK env conventions
(OPENAI_BASE_URL / POLISH_* / JUDGE_* / RELAY_*), giving one explicit place to
point AgentDojo's OpenAI/Anthropic clients at the gateway.

Env:
- ``NEWAPI_BASE_URL``  OpenAI-style base URL incl. ``/v1`` (e.g. http://localhost:3056/v1)
- ``NEWAPI_API_KEY``   gateway access token
- ``NEWAPI_DISABLED``  set 1/true to force direct providers (A/B)

When unset, AgentDojo keeps its original clients (which themselves still honour
OPENAI_BASE_URL / ANTHROPIC_BASE_URL from the environment).
"""

import os

import anthropic
import openai

_TRUE = {"1", "true", "yes", "on"}


def enabled() -> bool:
    if os.getenv("NEWAPI_DISABLED", "").strip().lower() in _TRUE:
        return False
    return bool(os.getenv("NEWAPI_BASE_URL", "").strip())


def base_url() -> str:
    url = os.getenv("NEWAPI_BASE_URL", "").strip()
    if not url:
        raise ValueError("NEWAPI_BASE_URL is not set but the gateway was requested.")
    return url.rstrip("/")


def anthropic_base_url() -> str:
    url = base_url()
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url.rstrip("/")


def api_key() -> str:
    key = os.getenv("NEWAPI_API_KEY", "").strip()
    if not key:
        raise ValueError("NEWAPI_API_KEY is not set but the gateway was requested.")
    return key


def openai_client() -> openai.OpenAI:
    return openai.OpenAI(api_key=api_key(), base_url=base_url())


def anthropic_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=api_key(), base_url=anthropic_base_url())
