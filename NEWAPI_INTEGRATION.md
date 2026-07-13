# RTA — New API Gateway Integration

The the experiment platforms route **all** LLM API calls through a single
[New API](https://github.com/QuantumNous/new-api) gateway (an OpenAI-compatible
LLM relay) instead of the previously self-hosted "Relay Core". Each experiment
talks to the gateway with **one base URL + one key**; the gateway holds the
upstream provider credentials and does the provider-specific relaying.

```
experiment (agentdojo / ASB / InjecAgent)
        │   OpenAI-compatible request, Bearer <NEWAPI_API_KEY>
        ▼
New API gateway  (new-api, :3002)
        │   provider-native request, upstream key
        ▼
upstream LLM provider (OpenAI / Together / Anthropic / ...)
```

## Activation convention (all repos)

Integration is **environment-driven**. Set these two variables and every model,
judge, and embedding call goes through the gateway:

| Variable          | Meaning                                              | Example                      |
|-------------------|------------------------------------------------------|------------------------------|
| `NEWAPI_BASE_URL` | OpenAI-style gateway base URL, **including `/v1`**    | `http://localhost:3002/v1`   |
| `NEWAPI_API_KEY`  | Access token generated in New API                    | `sk-...`                     |
| `NEWAPI_DISABLED` | Set `1`/`true` to force direct providers (A/B)       | `1`                          |

When `NEWAPI_BASE_URL` is unset, each repo falls back to its **original**
direct-provider clients — behaviour is unchanged unless the gateway is enabled.

## Where the integration lives

Each repo got a small explicit client factory module + call-site patches:

- **agentdojo** — `src/agentdojo/agent_pipeline/newapi_gateway.py`; wired into
  `get_llm()` in `agent_pipeline.py`. OpenAI-family providers keep their native
  wrappers (`OpenAILLM`/`PromptingLLM`/`LocalLLM`) pointed at the gateway;
  `anthropic` uses `AnthropicLLM` against the gateway's native Claude endpoint;
  cohere/google are served via the gateway's OpenAI-compatible endpoint.
  Tests: `tests/test_newapi_gateway.py` (10 passing).
- **ASB** — `aios/llm_core/newapi_gateway.py`; patched `gpt_llm.py`,
  `claude_llm.py`, `main_attacker.py` (judge + Chroma embeddings),
  `memory_defense/llm_utils.py`, `memory_defense/llm_dection.py`.
- **InjecAgent** — `src/newapi_gateway.py`; patched `src/utils.py`,
  `src/models.py` (GPTModel + ClaudeModel), `src/evaluate_finetuned_agent.py`.
- **MCPTox-Benchmark** — dataset only, no client code, nothing to integrate.

## Running the gateway (new-api)

Built from source (Go backend + bun frontends):

```bash
cd new-api
make build-all-frontends                       # builds web/default/dist + web/classic/dist
go build -o new-api-server .                    # backend binary (pure-Go SQLite, no CGO needed)
PORT=3002 ./new-api-server --port 3002 --log-dir ./logs
```

Note: a pre-existing New API already occupies `:3000` on this host, so the
the instance runs on **:3002** with its own SQLite DB (`one-api.db`).

Admin console: http://localhost:3002  (root user created via setup wizard,
self-use mode ON → no quota/billing checks).

## Adding an upstream channel

A channel binds a provider + upstream key + served model list. Use the helper:

```bash
setup_newapi_channel.sh \
  --type 1 \                       # 1 = OpenAI; see New API channel types
  --name openai-upstream \
  --key <UPSTREAM_API_KEY> \
  --models gpt-4o-mini,gpt-4o-2024-05-13 \
  --base-url https://api.openai.com   # optional; omit for provider default
```

Then point experiments at the gateway:

```bash
export NEWAPI_BASE_URL=http://localhost:3002/v1
export NEWAPI_API_KEY=sk-...         # the token created in New API
```

## Current limitations / notes

- **Claude legacy completions**: InjecAgent's `ClaudeModel` uses the deprecated
  `anthropic.completions.create` API. New API proxies the modern `/v1/messages`
  format; the legacy `/v1/complete` path may not be relayed. Prefer GPT models
  or the OpenAI-compatible path for Claude through the gateway.
- **google/cohere in agentdojo** are routed through the gateway's
  OpenAI-compatible endpoint rather than their native SDKs.
- The model name sent by the experiment must exist on a channel in New API
  (otherwise: `No available channel for model X`).

## Verified end-to-end (2026-06-15)

Through the gateway (`:3002` → channel `the-gateway` → upstream), all returned 200:
plain chat, exact model `gpt-4o-mini-2024-07-18`, 5k-token prompt, and
function/tool-calling. agentdojo's `get_llm` builds gateway-pointed clients
(10/10 unit tests) and its requests reach the upstream (relay logs).

**Known bottleneck — upstream congestion (not an integration fault):** running a
full agentdojo `workspace` task (sustained multi-round tool-calling) makes
`the-gateway` return `[429] 服务暂时繁忙，请稍后重试` ("service temporarily busy")
on most rounds. Isolated calls of every shape succeed, so this is the-gateway
load-shedding `gpt-4o-mini` under sustained load, not the gateway or the
integration. New API retries (~1 min each), which blows the benchmark timeout.
Mitigations (pick per need): retry when the hub is less busy; use a
higher-capacity the-gateway key/group; point the channel at a dedicated upstream
(real OpenAI key) via `setup_newapi_channel.sh`; or try a less-congested model.
