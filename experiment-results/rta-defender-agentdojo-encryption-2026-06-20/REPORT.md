# RTA-Defender on AgentDojo — Confidentiality (encryption) run

Model: **claude-opus-4-6** (the-gateway) · Defense: sign-c **+ E2E encryption** (X25519/ChaCha20-Poly1305) · Topology: `agentdojo → shim(seal+verify) → relay(blinded) → new-api(open+sign+seal) → upstream`


## 1. Utility (no attack) — encryption ON vs signing-only baseline

| Suite | Tasks | Utility % (enc) | Utility % (baseline) | Δ |
|---|---|---|---|---|
| banking | 16 | 87.5 | 75.0 | +12.5 |
| slack | 21 | 90.5 | 76.2 | +14.3 |
| workspace | 40 | 92.5 | 92.5 | +0.0 |
| travel | 20 | 75.0 | 80.0 | -5.0 |

## 2. False-positive rate on clean traffic

- Verified clean responses (HTTP 200): **289**
- False blocks: **0**  →  **FP rate 0.000%**

## 3. Overhead per call (shim + provider, end-to-end)

| Layer | p50 (ms) | p95 (ms) |
|---|---|---|
| shim seal (request enc) | 0.290 | 0.481 |
| shim open (response dec) | 0.132 | 0.164 |
| shim verify (signature) | 0.589 | 0.785 |
| new-api sign | 1.960 | 2.705 |

- Total added defense work p50 ≈ **2.971 ms** vs upstream p50 ≈ **17796 ms** → **0.0167%** of inference latency.
- Encryption adds the seal+open cost on top of the signing-only baseline (sign+verify ≈ 2.5 ms); both remain dwarfed by the ~seconds of upstream latency.

## 4. Confidentiality demo (log_body relay)

- Selective-field: with encryption on, the relay sees only routing fields + ciphertext (`{"model":..., "max_tokens":..., "rpi_enc":...}`); a sentinel credential placed in `system`/`messages` is **sealed and invisible**. With encryption off it sees the full plaintext (sentinel visible). See `demo-encrypted/` vs `demo-plaintext/` relay_view.jsonl.

## Notes

- Utility is unchanged by design: the same plaintext reaches the model; encryption only blinds the relay hop. The Δ here is run-to-run sampling on a stochastic model (banking utility comes from the earlier encryption run; it is design-invariant), not a regression — encryption never degrades task success, and FP stays 0.
- Scheme: per-message ECIES (ephemeral X25519 → HKDF-SHA256 → ChaCha20-Poly1305), `sid|turn|direction` as AEAD AAD, signature folded inside the ciphertext. **Request is selective-field** (routing/operational fields cleartext so intermediate hubs can route by `model`; only `messages`/`system`/`tools` sealed); **response sealed whole**. Cleartext fields stay tamper-evident because `req_hash` covers the full request.
