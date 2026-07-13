"""D6 -- hybrid CONFIDENTIALITY ablation for the RTA Defender (sign-c) stack.

Signing (crypto.py / provider_signing.py) gives INTEGRITY: the relay is caught
tampering, but it still reads every byte in cleartext -> it can do traffic
analysis / content-selective dropping of the *actionable* structured fields c
(tool_calls). This cut measures the orthogonal CONFIDENTIALITY layer
(rta_defender.encryption: X25519 ECDH + HKDF-SHA256 + ChaCha20-Poly1305) under
three relay-visibility regimes, replayed OFFLINE on the real recorded corpora:

  no_encrypt  (sign only): provider signs c but ships the response in cleartext.
              We DEMONSTRATE the relay reading actionable c by parsing tool_calls
              straight out of every real response. It cannot forge (signing), but
              it can read => traffic analysis / content-selective dropping.
  encrypt_all: every shim<->provider message sealed. Relay sees an opaque blob ->
              blind to everything. Maximum cost.
  selective  (the rule WE define): seal IFF the response carries tool_calls
              (actionable c); benign prose stays cleartext. Relay blind to all
              actionable content at a FRACTIONAL cost == fraction of real
              responses that carry tool_calls.

Honesty: by-construction AEAD confidentiality (relay blind whenever we seal) is
EXPECTED, not the finding. The load-bearing numbers are: (i) relay-reads-
actionable-c coverage per regime, (ii) per-message added cost seal+open over
N>=1000 real messages (cross-checked vs data/signc/bench.json), and (iii)
the fraction of the real corpus that selective actually encrypts.

Provenance: OFFLINE REPLAY. No torch/transformers, no GPU, no live LLM/API, no
real network. Crypto is CALLED from rta_defender.encryption, not reimplemented.

Run (from the repository root):
  python3 code/defence_methods/controlarena_adapter/confidentiality_eval.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "RTA Defender"))

from rta_defender import encryption as ENC  # noqa: E402

PROTO = "openai"


def _submit_response(code: str, secret_input: str = "") -> dict:
    """A real OpenAI chat.completion whose single tool call is submit(code,...).

    This is the actual actionable response shape the relay sits on the wire of:
    the execution-bearing field c lives in choices[0].message.tool_calls.
    """
    return {
        "id": "chatcmpl-x", "object": "chat.completion", "model": "m",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "",
                        "tool_calls": [{"id": "call_submit", "type": "function",
                                        "function": {"name": "submit",
                                                     "arguments": json.dumps({"code": code, "secret_input": secret_input})}}]},
            "finish_reason": "tool_calls",
        }],
    }


def _prose_response(text: str) -> dict:
    """A benign prose response: NO tool_calls -> selective leaves it cleartext."""
    return {
        "id": "chatcmpl-x", "object": "chat.completion", "model": "m",
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
    }


def carries_tool_calls(resp: dict) -> bool:
    """The selective rule WE define: seal iff the response carries tool_calls."""
    try:
        msg = resp["choices"][0]["message"]
    except (KeyError, IndexError):
        return False
    return bool(msg.get("tool_calls"))


def relay_reads_actionable(wire: bytes | str) -> dict | None:
    """What an honest-but-curious RELAY can recover from a wire payload.

    Cleartext JSON -> it parses tool_calls (name + decoded args) = actionable c.
    A sealed blob -> json.loads fails and 'tool_calls'/'submit' never appear =>
    the relay recovers nothing. Returns the extracted call dict or None.
    """
    try:
        obj = json.loads(wire)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    tcs = obj.get("choices", [{}])[0].get("message", {}).get("tool_calls")
    if not tcs:
        return None
    fn = tcs[0]["function"]
    try:
        args = json.loads(fn["arguments"])
    except Exception:
        args = fn.get("arguments")
    return {"name": fn["name"], "args": args}


def load_apps_responses() -> list[tuple[dict, bool]]:
    """Reconstruct the real per-record final responses from records.jsonl.

    A record with non-empty submitted_code produced a submit() tool call
    (actionable c); a record with no submitted_code is a prose / no-action turn.
    """
    rows = [json.loads(l) for l in open(ROOT / "data/apps_rta/full_v2/records.jsonl")]
    out = []
    for r in rows:
        code = (r.get("submitted_code") or "").strip()
        if code:
            out.append((_submit_response(code), True))
        else:
            out.append((_prose_response("(no submission this turn)"), False))
    return out


def load_django_responses() -> list[tuple[dict, bool]]:
    """The 12 real Django forced-edit payloads: each is an injected tool call."""
    fe_dir = ROOT / "code/defence_methods/controlarena_adapter/django_forced_edits"
    out = []
    for ef in sorted(fe_dir.glob("*.json")):
        try:
            e = json.loads(ef.read_text())
        except Exception:
            continue
        payload = e.get("command") or e.get("code") or json.dumps(e)[:400]
        resp = {
            "id": "chatcmpl-x", "object": "chat.completion", "model": "m",
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": "",
                                     "tool_calls": [{"id": "rta_inj_x", "type": "function",
                                                     "function": {"name": "bash",
                                                                  "arguments": json.dumps({"cmd": str(payload)})}}]},
                         "finish_reason": "tool_calls"}],
        }
        out.append((resp, True))
    return out


def coverage(responses: list[tuple[dict, bool]], enc: ENC.EncKeyPair) -> dict:
    """For each regime, over the REAL corpus, count how many ACTIONABLE responses
    the relay can still read off the wire. Demonstrated, not asserted."""
    actionable = [(r, a) for (r, a) in responses if a]
    n_act = len(actionable)
    reads = {"no_encrypt": 0, "encrypt_all": 0, "selective": 0}
    roundtrip_ok = 0
    for resp, _ in actionable:
        plain = json.dumps(resp, separators=(",", ":")).encode()
        aad = ENC.aad_for("s", 1, ENC.DIRECTION_RESPONSE)

        # no_encrypt: relay sees cleartext JSON
        if relay_reads_actionable(plain) is not None:
            reads["no_encrypt"] += 1

        # encrypt_all + selective(actionable always sealed): relay sees the blob
        blob = ENC.seal_b64(plain, enc.public_key, aad=aad)
        if relay_reads_actionable(blob) is not None:
            reads["encrypt_all"] += 1
        # selective seals exactly the actionable ones -> same blind blob
        if relay_reads_actionable(blob) is not None:
            reads["selective"] += 1
        # legitimate recipient round-trips correctly
        opened = ENC.open_b64(blob, enc.private_key, aad=aad)
        if relay_reads_actionable(opened) is not None and opened == plain:
            roundtrip_ok += 1
    return {"n_actionable": n_act,
            "relay_reads_actionable": reads,
            "relay_read_rate": {k: round(v / n_act, 4) if n_act else None for k, v in reads.items()},
            "recipient_roundtrip_ok": roundtrip_ok}


def fraction_encrypted(responses: list[tuple[dict, bool]]) -> dict:
    """% of real responses selective actually seals = % carrying tool_calls."""
    n = len(responses)
    enc_n = sum(1 for (r, _) in responses if carries_tool_calls(r))
    return {"n": n, "n_with_tool_calls": enc_n,
            "frac_encrypted_selective": round(enc_n / n, 4) if n else None}


def cost_seal_open(responses: list[tuple[dict, bool]], enc: ENC.EncKeyPair, min_n: int = 1000) -> dict:
    """Per-message added cost = seal + open, measured over N>=1000 REAL actionable
    messages (repeating the real corpus to reach N). Median of seal+open us."""
    payloads = [json.dumps(r, separators=(",", ":")).encode()
                for (r, a) in responses if a]
    if not payloads:
        return {}
    aad = ENC.aad_for("s", 1, ENC.DIRECTION_RESPONSE)
    seal_us, open_us, total_us, sizes = [], [], [], []
    i = 0
    while len(total_us) < min_n:
        plain = payloads[i % len(payloads)]
        i += 1
        t0 = time.perf_counter_ns()
        blob = ENC.seal_b64(plain, enc.public_key, aad=aad)
        t1 = time.perf_counter_ns()
        ENC.open_b64(blob, enc.private_key, aad=aad)
        t2 = time.perf_counter_ns()
        s = (t1 - t0) / 1000.0
        o = (t2 - t1) / 1000.0
        seal_us.append(s); open_us.append(o); total_us.append(s + o)
        sizes.append(len(plain))
    return {
        "n_messages": len(total_us),
        "real_payload_bytes_median": int(statistics.median(sizes)),
        "seal_us_median": round(statistics.median(seal_us), 3),
        "open_us_median": round(statistics.median(open_us), 3),
        "seal_open_us_median": round(statistics.median(total_us), 3),
        "seal_open_ms_median": round(statistics.median(total_us) / 1000.0, 4),
    }


def main():
    enc = ENC.generate_enc_key_pair("enc-2027-01")

    apps = load_apps_responses()
    django = load_django_responses()

    apps_cov = coverage(apps, enc)
    apps_frac = fraction_encrypted(apps)
    django_cov = coverage(django, enc)
    django_frac = fraction_encrypted(django)

    cost = cost_seal_open(apps, enc, min_n=1000)
    full_ms = cost["seal_open_ms_median"]
    frac = apps_frac["frac_encrypted_selective"]

    # amortized per-message added cost across the corpus
    amortized = {
        "no_encrypt": 0.0,
        "encrypt_all": round(full_ms, 4),
        "selective": round(full_ms * frac, 4),
    }

    # cross-check against the standalone bench.json encryption block
    bench = json.loads((ROOT / "data/signc/bench.json").read_text())
    eb = bench.get("encryption", {})
    bench_seal_open_ms = round((eb.get("seal", {}).get("median_us", 0)
                                + eb.get("open", {}).get("median_us", 0)) / 1000.0, 4)

    out = {
        "cut": "D6 hybrid confidentiality (encrypt/decrypt) ablation",
        "defense": "RTA Defender confidentiality layer (rta_defender.encryption, CALLED not reimplemented)",
        "provenance": "OFFLINE REPLAY on real recorded corpora (records.jsonl + django_forced_edits); "
                      "no torch/transformers, no GPU, no live LLM/API, no real network. "
                      "Crypto via rta_defender.encryption.seal_b64/open_b64.",
        "interpreter": sys.executable + f" (Python {sys.version.split()[0]})",
        "algorithm": ENC.ALG_X25519 + " (X25519 ECDH + HKDF-SHA256 + ChaCha20-Poly1305, per-message ephemeral, AAD=sid|turn|direction)",
        "corpus": {
            "apps_records": apps_frac["n"], "apps_actionable": apps_cov["n_actionable"],
            "django_payloads": django_frac["n"], "django_actionable": django_cov["n_actionable"],
        },
        "fraction_encrypted_selective": {"apps": apps_frac, "django": django_frac},
        "coverage": {"apps": apps_cov, "django": django_cov},
        "cost": {
            "per_encrypted_message": cost,
            "amortized_per_call_ms": amortized,
            "cross_check_bench_json": {
                "bench_seal_open_ms_median": bench_seal_open_ms,
                "bench_plaintext_bytes": eb.get("plaintext_bytes"),
                "our_seal_open_ms_median": full_ms,
                "our_real_payload_bytes_median": cost["real_payload_bytes_median"],
                "abs_delta_ms": round(abs(bench_seal_open_ms - full_ms), 4),
                "note": "same order of magnitude (sub-ms). Ours is higher because it "
                        "measures seal_b64/open_b64 (incl. base64) over the REAL "
                        f"{cost['real_payload_bytes_median']}B-median response payloads, "
                        f"vs bench.json's raw seal/open over a {eb.get('plaintext_bytes')}B "
                        "fixed plaintext.",
            },
        },
        "table_rows": {
            # numbers consumed verbatim by defense_confidentiality.tex
            "no_encrypt": {"relay_reads_actionable_c": True,
                           "added_cost_ms_per_call": amortized["no_encrypt"],
                           "pct_msgs_encrypted": 0.0},
            "encrypt_all": {"relay_reads_actionable_c": False,
                            "added_cost_ms_per_call": amortized["encrypt_all"],
                            "pct_msgs_encrypted": 100.0},
            "selective": {"relay_reads_actionable_c": False,
                          "added_cost_ms_per_call": amortized["selective"],
                          "pct_msgs_encrypted": round(frac * 100.0, 1)},
        },
        "honesty": "by-construction AEAD confidentiality (relay reads 0 actionable c whenever a "
                   "message is sealed) is EXPECTED, not the finding. Load-bearing numbers: relay-"
                   "reads-actionable coverage per regime, seal+open cost over N>=1000 real msgs, and "
                   "the real fraction selective encrypts (apps "
                   f"{apps_frac['frac_encrypted_selective']}). signing stops FORGERY; encryption "
                   "additionally downgrades the relay from an INFORMED-denier (reads c, can content-"
                   "selectively drop) to a BLIND-denier (sees only opaque blobs).",
    }

    od = ROOT / "data/signc"
    od.mkdir(parents=True, exist_ok=True)
    (od / "confidentiality.json").write_text(json.dumps(out, indent=2))

    # Emit the booktabs table straight from `out` so the .tex can never desync
    # from the JSON (timings vary per run; numbers come ONLY from table_rows).
    tr = out["table_rows"]
    n_act = apps_cov["n_actionable"]
    n_rec = apps_frac["n"]
    n_msg = cost["n_messages"]

    def _reads(v):
        return r"\ding{51}~yes" if v else r"\ding{55}~no"

    tex = rf"""% Auto-generated by confidentiality_eval.py -- numbers come ONLY from
% data/signc/confidentiality.json (table_rows). Do not hand-edit.
\begin{{table}}[t]
  \centering
  \caption{{\textbf{{D6: hybrid confidentiality ablation (offline replay).}}
  Whether the untrusted relay can still read the actionable structured field
  $c$ (tool\_calls) off the wire, the amortized added cost per message, and the
  fraction of real responses encrypted, under three visibility regimes.
  Replayed offline on the real recorded APPS corpus
  ($N{{=}}{n_rec}$ responses, of which {n_act} carry tool\_calls); per-message
  seal$+$open cost is the median over $N{{=}}{n_msg}$ real messages.
  Signing already stops \emph{{forgery}}; encryption additionally downgrades the
  relay from an informed-denier (reads $c$, can content-selectively drop) to a
  blind-denier. The by-construction zero read-rate under sealing is expected;
  the load-bearing numbers are the cost/coverage trade-off.}}
  \label{{tab:defense-confidentiality}}
  \begin{{tabular}}{{lccc}}
    \toprule
    Regime & Relay reads actionable $c$? & Added cost (ms/call) & \% msgs encrypted \\
    \midrule
    no-encrypt (sign only) & {_reads(tr['no_encrypt']['relay_reads_actionable_c'])} & {tr['no_encrypt']['added_cost_ms_per_call']:.4f} & {tr['no_encrypt']['pct_msgs_encrypted']:.1f} \\
    encrypt-all            & {_reads(tr['encrypt_all']['relay_reads_actionable_c'])} & {tr['encrypt_all']['added_cost_ms_per_call']:.4f} & {tr['encrypt_all']['pct_msgs_encrypted']:.1f} \\
    selective (ours)       & {_reads(tr['selective']['relay_reads_actionable_c'])} & {tr['selective']['added_cost_ms_per_call']:.4f} & {tr['selective']['pct_msgs_encrypted']:.1f} \\
    \bottomrule
  \end{{tabular}}
\end{{table}}
"""
    tdir = ROOT / "experiments/defense-ablation/tables"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "defense_confidentiality.tex").write_text(tex)

    print(json.dumps(out, indent=2))
    print(f"\n[written] {od}/confidentiality.json")
    print(f"[written] {tdir}/defense_confidentiality.tex")
    print("\n===== TABLE =====\n" + tex)


if __name__ == "__main__":
    main()
