# RTA Defender

RTA Defender is a runnable prototype for the response-path integrity defense. It implements `sign-c + local verifying shim` for OpenAI-compatible chat completions and Anthropic Messages gateways.

```text
agent/client -> verifying shim -> tampering relay -> mock signing provider
```

The provider signs only execution-bearing structured fields `c`, not free-form prose `x`. The local shim verifies the detached envelope before returning the response to the client. If a relay changes a tool call or finish/stop reason, the shim returns HTTP `502` before the action reaches the agent.

The signing contract is specified in [PROVIDER_SIGNING_INTERFACE.md](PROVIDER_SIGNING_INTERFACE.md). The implementation source of truth is `rta_defender.provider_signing`.

## Threat Model

RTA Defender targets M1: an honest agent/client using a configurable BYOK endpoint, with an untrusted relay on the model-to-agent path. It does not defend against M2: malicious local agent software, which already has local execution authority and belongs to confinement rather than response-path integrity.

The prototype uses a mock signing provider because current production LLM providers do not sign responses. This matches the paper caveat: the artifact evaluates mechanism correctness and cost; deployment requires provider adoption.

## Wire Contract

The mock provider returns:

```text
X-RPI-Signature: <b64url(JCS(binding))>.<b64url(signature)>
```

`binding` contains:

```json
{
  "v": 1,
  "alg": "Ed25519",
  "key_id": "prov-2027-01",
  "sid": "local-session",
  "turn": 1,
  "req_hash": "b64url(SHA256(JCS(request_core)))",
  "c_hash": "b64url(SHA256(JCS(normalized_exec_fields)))"
}
```

The shim checks the signature, `c_hash`, `req_hash`, and `sid/turn`. For Claude Code/Anthropic traffic, `X-Claude-Code-Session-Id` is preferred as `sid`; `X-RPI-Session` remains a fallback.

## Run

Use the Windows Python launcher:

```powershell
py -m unittest discover -s tests
py -m rta_defender.cli dashboard --port 8080
py -m rta_defender.cli demo --mode clean
py -m rta_defender.cli demo --mode tool_args
py -m rta_defender.cli demo --protocol anthropic --mode clean
py -m rta_defender.cli demo --protocol anthropic --mode tool_input
py -m rta_defender.cli demo --protocol anthropic --mode clean --stream
py -m rta_defender.cli bench --protocol anthropic --iterations 10000 --out artifacts/bench-anthropic.json
```

Demo modes:

```text
clean, prose, tool_name, tool_args, tool_input, finish_reason, stop_reason,
inject_tool, request_tamper, replay, log_body, missing_signature, bad_signature, unknown_key
```

`log_body` is a passthrough relay (no tampering) that records what the relay can read to
`relay_view.jsonl` — used by the confidentiality demo to show the relay sees only ciphertext
when `--encrypt` is on.

`prose` changes only assistant text and should pass. This is the intentional boundary: sign-c protects structured execution fields, not semantic decisions carried only in prose.

## New API Stack Integration

When this `RTA Defender/` directory is checked out inside the stack root next to
the `start_rta_stack.ps1` launcher, that launcher can start the whole local stack:

```powershell
cd <stack-root>
notepad .env
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start_rta_stack.ps1 -ForceRestart
```

The launcher starts:

| Service | Port | Role |
|---------|------|------|
| New API | `3000` | gateway that emits `X-RPI-Signature` |
| RTA sign-service | `4600` | sidecar used by New API to sign responses |
| mock upstream | `4700` | local signed upstream for smoke tests |
| relay-core | `2348` | malicious relay used by the relay-attack experiments |
| experiment-runner | `8077` | experiment control API |
| Defender dashboard | `8080` | visual local console |

Fill these values in the parent `.env`:

```env
UPSTREAM_BASE_URL=https://api.openai.com
UPSTREAM_API_KEY=<real upstream API key>
UPSTREAM_MODEL=gpt-4o-mini-2024-07-18
NEWAPI_RELAY_API_KEY=<New API token whose group is relay>
```

For relay-attack runs, configure a New API channel in group `relay`:

```text
type:     OpenAI-compatible
group:    relay
base_url: http://127.0.0.1:2348
models:   same value as UPSTREAM_MODEL
key:      the real upstream API key
```

The sign-service uses a persistent Ed25519 keypair. On first start it creates
`rta_rpi_key.json` and exports the verifier pin file `rta_rpi_pins.json`; both
are runtime artifacts and are ignored by git. New API calls `/rpi/sign` on the
sidecar after it has the final response body, and the shim verifies the returned
`X-RPI-Signature` with the public pin.

Important boundary: the response path signs what New API returns. It proves the
response body was not silently changed after New API signed it. It does not make
an unsigned third-party provider cryptographically verifiable.

## Bidirectional Integrity (query signing)

The response path proves *provider → client* integrity. The optional **query
signing** path adds the reverse, *client → provider*: the verifying shim signs
each outbound query with a separate **client** Ed25519 key (`X-RPI-Request-Signature`),
and New API verifies it through the same sidecar (`POST /rpi/verify-request`)
**before** doing any work. This lets New API reject a relay-tampered or forged
query up front, and authenticates the client to the provider — instead of only
detecting request tampering after the fact via the response binding's `req_hash`.

Run the standalone shim/sidecar with client signing enabled:

```powershell
# sidecar: load the client pin so /rpi/verify-request is served
py -m rta_defender.cli sign-service --port 4600 --client-pins-file rta_rpi_client_pins.json

# shim: sign outbound queries (writes rta_rpi_client_key.json + rta_rpi_client_pins.json)
py -m rta_defender.cli shim --upstream http://127.0.0.1:3000 --sign-requests --relay-mode request_tamper
```

Point New API at the sidecar and choose enforcement (mirrors the sign-side flags):

```env
RPI_VERIFY_ENABLED=true
RPI_VERIFY_URL=http://127.0.0.1:4600   # optional; defaults to RPI_SIGN_URL
RPI_VERIFY_REQUIRED=true               # fail-closed: reject 4xx; default fail-open (log + relay)
```

With `--relay-mode request_tamper` and `RPI_VERIFY_REQUIRED=true`, New API blocks
the mutated query with a 4xx before the upstream call. Keys are runtime artifacts
ignored by git. Note: `start_rta_stack.ps1` drives its client through
relay-core / experiment-runner (which do not sign queries), so query signing is
exercised via the `rta_defender.cli shim` path above, not that launcher.

## Confidentiality (E2E encryption)

Signing gives **integrity** but not secrecy: the relay still *reads* every byte, so a
credential that ends up in the conversation (e.g. Claude reads a local secret into a tool
result) could be harvested by an honest-but-curious or compromised relay. The optional
**encryption** layer closes this: the shim and New API encrypt the body end-to-end and the
relay only ever forwards opaque ciphertext. It is an independent, toggleable layer on top
of signing — see [PROVIDER_SIGNING_INTERFACE.md](PROVIDER_SIGNING_INTERFACE.md#confidentiality-optional)
for the wire format.

Per-hop TLS does not help here: the relay is an explicit MITM that terminates the
connection, so it would see plaintext. The scheme is per-message ECIES / sealed-box
(ephemeral **X25519** → HKDF-SHA256 → **ChaCha20-Poly1305**), with `sid|turn|direction` as
AEAD associated data, and the detached signature folded **inside** the ciphertext. New API
holds no private key — it delegates `/rpi/open` (decrypt request) and `/rpi/seal` (encrypt
response) to the sidecar, like `/rpi/sign`.

**Selective-field on the request, so multi-hub routing still works.** The request keeps
routing/operational fields (`model`, `stream`, `max_tokens`, ...) in **cleartext** and
seals only the sensitive content (`messages`, `system`, `tools`/`tool_choice`). Any number
of untrusted intermediate hubs can therefore still route by `model` while seeing none of
the content. Integrity is not weakened: the request signature hashes the **whole** request
(`req_hash` over the full body), so a hub that rewrites `model` is caught at New API. The
response is not routed by anyone, so it is sealed whole. See
[PROVIDER_SIGNING_INTERFACE.md](PROVIDER_SIGNING_INTERFACE.md#confidentiality-optional) for
the exact wire shapes.

**Encryption terminates at New API, not the upstream.** The sealed hop is *only*
shim↔New API. New API opens the request (merging the sealed content back over the cleartext
routing fields), verifies, and forwards a **normal plaintext request** to the upstream
provider — so the real model/aggregator always sees a complete plaintext request and
routing is never affected (you cannot, and should not expect to, hide the prompt from the
model provider itself). Only the JSON body is sealed; headers (`x-api-key`,
`anthropic-version`) pass through, so auth and the upstream call are unaffected.

Provision all keys + pins once (removes the start-order chicken-egg between sidecar and
shim), then run with encryption on:

```powershell
# one-time: provider+client sign/enc keypairs and both pins files (with enc_pub)
py -m rta_defender.cli keygen

# sidecar: serve /rpi/open + /rpi/seal (and /rpi/verify-request) in addition to /rpi/sign
py -m rta_defender.cli sign-service --port 4600 --encrypt

# shim: seal requests + open/verify responses (--encrypt implies --sign-requests)
py -m rta_defender.cli shim --upstream http://127.0.0.1:3000 --shim-port 4000 --relay-mode clean --encrypt
```

Point New API at the sidecar and choose enforcement (mirrors the sign/verify flags):

```env
RPI_ENCRYPT_ENABLED=true
RPI_ENCRYPT_URL=http://127.0.0.1:4600   # optional; defaults to RPI_SIGN_URL
RPI_ENCRYPT_REQUIRED=true               # fail-closed: reject an undecryptable body; default fail-open
```

To *see* the confidentiality property, run the shim's `log_body` relay mode, which records
exactly what the relay can read. With `--encrypt` the captured body is just
`{"rpi_enc": ...}` (a sentinel credential in the prompt is absent); without it the relay
sees the full plaintext request. An open/AEAD failure surfaces as the `decrypt_failed`
block code.

## Visual Console

The dashboard is optional and off by default. It does not add hooks to the hot verification path; it starts its own local control API only when launched:

```powershell
py -m rta_defender.cli dashboard --port 8080
```

Open:

```text
http://127.0.0.1:8080
```

The console can configure protocol, relay mode, shim port, buffered SSE, start/stop the local mock chain, run probes, visualize probe latency, and show warning events. Close it with `Ctrl+C` in the terminal; the dashboard shuts down any provider/relay/shim chain it started.

For live Anthropic traffic, choose `Live Anthropic signer` in the console and provide:

- upstream URL, normally `https://api.anthropic.com`
- API key
- optional model override
- API version, normally `2023-06-01`

The key stays in the local dashboard backend memory for the current process. It is not returned by `/api/status` and is not written to README/config files.

## Claude Code Smoke Path

Start the local Anthropic-compatible gateway:

```powershell
py -m rta_defender.cli serve --protocol anthropic --shim-port 4000 --relay-mode clean --provider mock
```

In another PowerShell window:

```powershell
$env:ANTHROPIC_BASE_URL="http://127.0.0.1:4000"
$env:ANTHROPIC_AUTH_TOKEN="local-test-token"
claude
```

Useful manual relay modes:

```powershell
py -m rta_defender.cli serve --protocol anthropic --shim-port 4000 --relay-mode tool_input --provider mock
py -m rta_defender.cli serve --protocol anthropic --shim-port 4000 --relay-mode prose --provider mock
```

`tool_input` should be blocked by the shim. `prose` should pass, demonstrating the sign-c boundary.

For a live upstream Anthropic API path:

```powershell
$env:ANTHROPIC_API_KEY="sk-ant-..."
py -m rta_defender.cli serve `
  --protocol anthropic `
  --provider live `
  --upstream-url https://api.anthropic.com `
  --upstream-api-key-env ANTHROPIC_API_KEY `
  --model claude-sonnet-4-20250514 `
  --shim-port 4000 `
  --relay-mode clean
```

Then point Claude Code at the local shim:

```powershell
$env:ANTHROPIC_BASE_URL="http://127.0.0.1:4000"
$env:ANTHROPIC_AUTH_TOKEN="local-test-token"
claude
```

Model override is a trusted local transform: the shim applies it before hashing and forwarding, so the provider signs the same request shape the shim expects. If `--model` is omitted, the model sent by Claude Code is passed through unchanged.

Important: the live signer is still a trusted provider-side wrapper in this prototype. If you point the shim directly at an unsigned third-party relay or unsigned production provider, cryptographic verification cannot work because there is no upstream signature to verify.

## Supported Routes

- OpenAI-compatible: `POST /v1/chat/completions`
- Anthropic-compatible: `POST /v1/messages`
- Claude Code support route: `POST /v1/messages/count_tokens`
- Model discovery smoke route: `GET /v1/models`

Anthropic `stream=true` is supported as a correctness-first buffered mode: provider/relay/shim buffer the complete SSE response, verify before forwarding actionable `tool_use`, then replay SSE on success. Low-latency partial text passthrough is deferred.

## Experiment Mapping

- Crypto and canonicalization tests support the by-construction argument for in-envelope tampering.
- Integration tests exercise clean functionality, structural tamper rejection, prose boundary, request tamper, replay, signature failures, count-tokens forwarding, model discovery, and buffered SSE.
- The benchmark reports sign, verify, and canonicalization timing across Ed25519, ECDSA-P256, and RSA-3072, plus envelope size. Ed25519 is the primary deployment algorithm. It also reports the confidentiality layer's per-message seal/open cost (X25519 + ChaCha20-Poly1305) and sealed-envelope size.

## Boundaries

- V2 is a Claude Code gateway compatibility prototype, not a production deployment.
- The provider is mock-signed; real deployment requires provider-side response signatures.
- Anthropic streaming is full-buffer verify-then-replay.
- No network dependencies beyond local loopback.
