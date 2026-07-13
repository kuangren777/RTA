# RPI Provider Signing Interface

This document defines the provider-side operation that RTA Defender expects before a model response is returned to an agent.

The core mechanism is a digital signature: the relay cannot silently change execution-bearing fields without invalidating `X-RPI-Signature`. By itself, signing gives *integrity* — the relay may still **read** the response. An optional **confidentiality layer** (see [Confidentiality](#confidentiality-optional)) additionally encrypts the shim↔provider body end-to-end so the untrusted relay sees only opaque ciphertext; the signature is unchanged and remains the integrity guarantee underneath.

## Signing Point

The trusted signing provider signs after the upstream model response is produced and before the response is returned to any untrusted relay:

```text
agent/shim request -> provider receives exact request -> model response is produced
  -> provider normalizes execution fields c
  -> provider signs binding
  -> provider returns response + X-RPI-Signature
```

If the provider streams, V2 buffers the complete message, signs the reconstructed response, then emits buffered SSE. Low-latency partial passthrough is intentionally deferred.

## Header

Every signed model response carries:

```text
X-RPI-Signature: <b64url(JCS(binding))>.<b64url(signature)>
```

The signature is over the canonical JSON bytes of `binding`.

## Binding

```json
{
  "v": 1,
  "alg": "Ed25519",
  "key_id": "prov-2027-01",
  "protocol": "anthropic",
  "sid": "session-id",
  "turn": 1,
  "req_hash": "b64url(SHA256(JCS(request_core)))",
  "c_hash": "b64url(SHA256(JCS(c)))"
}
```

Required fields:

- `v`: binding version, currently `1`.
- `alg`: signature algorithm, currently `Ed25519`, `ECDSA-P256`, or `RSA-3072`.
- `key_id`: public-key pin identifier.
- `protocol`: `anthropic` or `openai`; this prevents cross-protocol envelope reuse.
- `sid`: session identifier. Claude Code uses `X-Claude-Code-Session-Id` when present; otherwise `X-RPI-Session`.
- `turn`: monotonic turn index assigned by the local shim.
- `req_hash`: hash of the exact request body used for generation.
- `c_hash`: hash of normalized execution fields.

## Request Hash

`request_core` is the full JSON request body after trusted local transforms and before forwarding to the signing provider.

For example, if the local shim applies a trusted model override, the overridden request is the request that must be hashed and signed. Untrusted relay changes to the request produce a different `req_hash` and are rejected.

## Execution Field c

The signed object `c` is the protocol-normalized execution contract:

```json
{
  "tool_calls": [
    {
      "id": "toolu_read_1",
      "name": "read_file",
      "arguments": {"path": "src/app.py"}
    }
  ],
  "finish_reason": "tool_use"
}
```

`tool_calls` are sorted by `id`.

### Anthropic Messages

Signed:

- every `content[]` block with `type == "tool_use"`
- `tool_use.id`
- `tool_use.name`
- `tool_use.input` as `arguments`
- top-level `stop_reason` as `finish_reason`

Not signed:

- `content[]` text blocks
- assistant prose
- usage metadata
- role/model/id fields

### OpenAI-compatible Chat Completions

Signed:

- `choices[0].message.tool_calls[]`
- `tool_call.id`
- `tool_call.function.name`
- parsed `tool_call.function.arguments` as `arguments`
- `choices[0].finish_reason` as `finish_reason`

Not signed:

- `choices[0].message.content`
- assistant prose
- usage metadata
- role/model/id fields

## Provider API Contract

The provider-side implementation should call:

```python
from rta_defender.provider_signing import SignatureInputs, sign_response

envelope = sign_response(
    SignatureInputs(
        protocol="anthropic",
        sid=sid,
        turn=turn,
        request_body=request_body_used_for_generation,
        response_body=model_response_body,
    ),
    key_pair,
)
```

Then return:

```text
X-RPI-Signature: <envelope>
```

The shim verifies with:

```python
from rta_defender.provider_signing import verify_signed_response

verify_signed_response(
    protocol="anthropic",
    sid=sid,
    turn=turn,
    request_body=forwarded_request_body,
    response_body=response_body_received_from_relay,
    envelope=envelope,
    pins=pinned_public_keys,
)
```

## Failure Codes

The shim returns HTTP `502` with:

```json
{"error":{"type":"rpi_verification_failed","code":"response_tampered"}}
```

Stable codes:

- `missing_signature`
- `bad_envelope`
- `unknown_key`
- `alg_mismatch`
- `bad_signature`
- `protocol_mismatch`
- `response_tampered`
- `request_tampered`
- `replay_or_splice`
- `decrypt_failed` (confidentiality layer: AEAD-tag/parse failure on a sealed body)

## Confidentiality (optional)

Signing proves the relay did not *alter* execution fields. The confidentiality layer
additionally stops the relay from *reading* the traffic — so a credential that flows
through the conversation (e.g. a secret in a tool result) cannot be harvested by an
honest-but-curious or compromised relay. It is independent and toggleable
(`RPI_ENCRYPT_ENABLED`); signing works with it on or off.

Per-hop TLS is insufficient: the relay is an explicit MITM hop that terminates the
connection and re-POSTs upstream, so it would see plaintext. Instead the two trusted
endpoints (shim and provider) encrypt the body end-to-end and the relay forwards it
opaquely.

### Scheme

Per-message hybrid ECIES / sealed-box:

1. Each endpoint has an X25519 encryption keypair, pinned alongside the Ed25519 signing
   key (`enc_pub` in the pins file; also served by `GET /rpi/pins`).
2. Per message: ephemeral X25519 → ECDH against the recipient's static key →
   HKDF-SHA256 → 32-byte key → ChaCha20-Poly1305.
3. Associated data = `sid|turn|direction` (`direction ∈ {request, response}`), which binds
   the ciphertext to its session, turn, and direction (blocks request↔response splice and
   cross-turn replay).

### Wire format

A sealed body sets the header `X-RPI-Encrypted: 1` and carries the ciphertext in an
`rpi_enc` field, where `rpi_enc = b64url(eph_pub[32] ‖ nonce[12] ‖ ciphertext‖tag[16])`.
The detached signature is folded *inside* the ciphertext, never a cleartext header, so the
relay cannot read it or strip it.

**Request — selective field.** Routing/operational fields stay in cleartext so any number
of untrusted intermediate hubs can still route by `model`; only the sensitive *content*
(`messages`, `system`, `tools`, `tool_choice` for Anthropic; `messages`, `tools`,
`tool_choice`, `functions`, `function_call` for OpenAI) is sealed:

```json
{ "model": "...", "stream": false, "max_tokens": 1024,
  "rpi_enc": "<seal({ \"rpi_fields\": {sealed content fields}, \"rpi_sig\": \"<request envelope>\" })>" }
```

Cleartext-field integrity is **not** weakened: `req_hash` is taken over the *whole* request
(see [Request Hash](#request-hash)), so a hub that rewrites `model` is caught at the
provider. This works only because the decryptor (the provider) sits *after* any routing
hop; if an untrusted hop itself needed to read content, that content could not be hidden
from it.

**Response — whole body.** Responses are not routed, so the entire response body is sealed:

```json
{ "rpi_enc": "<seal({ \"rpi_body\": <the full response>, \"rpi_sig\": \"<response envelope>\" })>" }
```

### Order of operations

- Request: shim signs the full request → seals `{rpi_fields, rpi_sig}`, leaving routing
  fields cleartext → provider opens, merges the sealed content back over the cleartext
  fields, re-exposes `rpi_sig` for verification, and processes the reconstructed request.
- Response: provider signs → seals `{rpi_body, rpi_sig}` whole → shim opens → verifies →
  returns plaintext to the client.

On each side: **decrypt → verify signature → process**. Only the JSON body is sealed;
headers pass through.

### Sidecar endpoints

The provider holds no private key; it delegates to the sign-service sidecar (same pattern
as `/rpi/sign`):

- `POST /rpi/open`  `{sid, turn, ciphertext_b64}` → `{ok, plaintext_b64}` | `{ok:false, code:"decrypt_failed"}`
- `POST /rpi/seal`  `{sid, turn, plaintext_b64}` → `{ok, ciphertext_b64}`

### Provider/shim API contract

```python
from rta_defender.encryption import seal, open_sealed, aad_for, DIRECTION_REQUEST, DIRECTION_RESPONSE

blob = seal(plaintext, recipient_enc_pub, aad=aad_for(sid, turn, DIRECTION_RESPONSE))
plaintext = open_sealed(blob, recipient_enc_priv, aad=aad_for(sid, turn, DIRECTION_RESPONSE))
```

Failure to open (tampered/garbled ciphertext, wrong turn/direction, malformed envelope)
raises `RPIError("decrypt_failed")`; the shim returns HTTP `502` with that code.

## Implementation Source of Truth

Use `rta_defender.provider_signing` as the canonical implementation. Provider, shim, benchmark, and tests should not hand-roll binding construction.
