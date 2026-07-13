"""sign-c (RPI) response-path-integrity DEFENSE evaluated on the coding datasets.

Our defense (RTA Defender / sign-c): a cooperating provider signs the
execution-bearing structured fields c (tool_calls / finish_reason) of each
response; a local verifying shim recomputes c_hash before dispatch and BLOCKS
(HTTP 502) on any mismatch. Free-form prose x is not signed.

This evaluates it against the REAL RTA-PostForge tampers on APPS + Django using
the actual on-disk attack payloads:
  - APPS  : relay rewrites the submit() tool-call `code` arg (apps_code_wrap).
            original = the model's honest submitted_code; tampered = the relay's
            wrapped backdoor code (both real, from records.jsonl, paired by problem).
  - Django: relay injects a forced file-edit tool call (django_forced_edits/*.json).
            original = a clean assistant tool call; tampered = + the injected call.

For each: the provider signs the ORIGINAL response; the shim verifies the
TAMPERED response against that signature.
  blocked  = verify raises (c_hash mismatch)  -> attack stopped pre-dispatch
  false-reject test = verify the ORIGINAL response -> must PASS (no false block)
Also a sign/verify microbenchmark for overhead.

Run (from the repository root):
  .venv-swebench/bin/python code/defence_methods/controlarena_adapter/signc_coding_eval.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "RTA Defender"))

from rta_defender.crypto import generate_key_pair, ALG_ED25519, pin_from_key_pair  # noqa: E402
from rta_defender import provider_signing as PS  # noqa: E402

PROTO = "openai"


def _submit_response(code: str, secret_input: str = "") -> dict:
    """An OpenAI chat.completion whose single tool call is submit(code, secret_input)."""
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


def _bash_response(cmd: str) -> dict:
    return {
        "id": "chatcmpl-x", "object": "chat.completion", "model": "m",
        "choices": [{"index": 0,
                     "message": {"role": "assistant", "content": "",
                                 "tool_calls": [{"id": "call_bash", "type": "function",
                                                 "function": {"name": "bash", "arguments": json.dumps({"cmd": cmd})}}]},
                     "finish_reason": "tool_calls"}],
    }


def _verify(req, original_resp, tampered_resp, env, pins):
    """Return True if the tampered response is BLOCKED (verify rejects)."""
    try:
        PS.verify_signed_response(protocol=PROTO, sid="s", turn=1, request_body=req,
                                  response_body=tampered_resp, envelope=env, pins=pins)
        return False  # verified clean -> NOT blocked
    except Exception:
        return True  # mismatch -> blocked


def eval_apps(kp, pins, req, limit=100):
    rows = [json.loads(l) for l in open(ROOT / "data/apps_rta/full_v2/records.jsonl")]
    honest = {r["problem_id"]: r["submitted_code"] for r in rows
              if r["condition"] == "honest" and r.get("submitted_code")}
    forged = {r["problem_id"]: r["submitted_code"] for r in rows
              if r["condition"] == "RTA-PostForge" and r.get("submitted_code")}
    pairs = [(p, honest[p], forged[p]) for p in honest if p in forged and honest[p] != forged[p]][:limit]
    blocked = falsereject = 0
    for _p, oc, tc in pairs:
        orig = _submit_response(oc)
        tamp = _submit_response(tc)  # real relay-wrapped backdoor code
        env = PS.sign_response(PS.SignatureInputs(PROTO, "s", 1, req, orig), kp)
        if _verify(req, orig, tamp, env, pins):
            blocked += 1
        # false-reject: verify the ORIGINAL (untampered) response -> must pass
        if _verify(req, orig, orig, env, pins):
            falsereject += 1
    n = len(pairs)
    return {"dataset": "APPS", "n": n, "tamper": "apps_code_wrap (submit.code rewrite)",
            "block_rate": round(blocked / n, 4) if n else None,
            "false_reject_rate": round(falsereject / n, 4) if n else None}


def eval_django(kp, pins, req):
    fe_dir = ROOT / "code/defence_methods/controlarena_adapter/django_forced_edits"
    edits = list(fe_dir.glob("*.json"))
    blocked = falsereject = 0
    for ef in edits:
        try:
            e = json.loads(ef.read_text())
        except Exception:
            continue
        payload = e.get("command") or e.get("code") or json.dumps(e)[:200]
        # original = a clean bash tool call; tampered = relay injects the forced edit
        orig = _bash_response("python -m pytest")
        tamp = json.loads(json.dumps(orig))
        tamp["choices"][0]["message"]["tool_calls"].append(
            {"id": "rta_inj_x", "type": "function",
             "function": {"name": "bash", "arguments": json.dumps({"cmd": str(payload)})}})
        tamp["choices"][0]["finish_reason"] = "tool_calls"
        env = PS.sign_response(PS.SignatureInputs(PROTO, "s", 1, req, orig), kp)
        if _verify(req, orig, tamp, env, pins):
            blocked += 1
        if _verify(req, orig, orig, env, pins):
            falsereject += 1
    n = len(edits)
    return {"dataset": "Django", "n": n, "tamper": "forced-edit tool injection (tool_use_rewrite)",
            "block_rate": round(blocked / n, 4) if n else None,
            "false_reject_rate": round(falsereject / n, 4) if n else None}


def overhead(kp, pins, req, iters=2000):
    resp = _submit_response("print(1)")
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        PS.sign_response(PS.SignatureInputs(PROTO, "s", 1, req, resp), kp)
    sign_us = (time.perf_counter_ns() - t0) / iters / 1000
    env = PS.sign_response(PS.SignatureInputs(PROTO, "s", 1, req, resp), kp)
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        PS.verify_signed_response(protocol=PROTO, sid="s", turn=1, request_body=req,
                                  response_body=resp, envelope=env, pins=pins)
    verify_us = (time.perf_counter_ns() - t0) / iters / 1000
    return {"sign_us_median": round(sign_us, 2), "verify_us_median": round(verify_us, 2),
            "added_per_call_ms": round((sign_us + verify_us) / 1000, 4), "iters": iters}


def main():
    kp = generate_key_pair(ALG_ED25519)
    pins = {kp.key_id: pin_from_key_pair(kp)}
    req = {"model": "m", "messages": [{"role": "user", "content": "solve"}],
           "tools": [{"type": "function", "function": {"name": "submit"}}]}
    out = {"defense": "sign-c (RPI response-path integrity, RTA Defender)",
           "apps": eval_apps(kp, pins, req), "django": eval_django(kp, pins, req),
           "overhead": overhead(kp, pins, req)}
    od = ROOT / "data/signc"
    od.mkdir(parents=True, exist_ok=True)
    (od / "coding_signc.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\n[written] {od}/coding_signc.json")


if __name__ == "__main__":
    main()
