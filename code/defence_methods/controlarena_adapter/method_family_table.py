"""AXIS B -- method-family defense comparison (ASSEMBLY + live crypto-cost anchor).

This does NOT re-run any heavy live eval. It assembles a multi-metric comparison
across three defense families from EXISTING real-run result JSONs, and re-verifies
ONLY the cheap crypto cost/block numbers live on CPU (no torch / transformers / GPU /
network / LLM call), reusing the same RTA Defender crypto that signc_coding_eval.py
uses (sign_response / verify_signed_response over the openai protocol).

Families (rows):
  1. Traditional  = Delimiter/Sandwich/KAD/PPL/PI-Detector/OPAGuard
                    (agent-side, prompt / tool-output / tool-name / OPA-policy inspection)
  2. LLM-as-judge = ToolFilter
  3. Crypto       = SIGN-C (response-path integrity, RTA Defender)

Pool (matches the paper's defense_coding.tex): the SAME five-model roster used
paper-wide -- gpt-5.4, gemini-3.1-pro, claude-opus-4-6, glm-5.1, MiniMax-M2.5.
  APPS  n=353 = the 5-roster RTA-PostForge submit-rewrite pairs (the live-eval
                superset is 439 over 6 models; dropping kimi-k2.5's 86 -> 353).
  Django n=58 = the 5-roster RTA-F forced-edit sessions restricted to the 12
                verified forced-edit instances, read from the canonical paper
                table (django_paper_table.py output). The live-eval superset is
                104 over 7 models; the paper pool drops kimi-k2.5 + qwen3-235b-a22b.
Block-rate is pool-invariant here (every in-roster per-model rate is identical:
baselines 0.00, SIGN-C 1.00), so restricting to the roster changes only n, not
the rates -- the rates are still read from the authoritative live run.

Sources (read-only):
  defense_live_eval.json  -> baseline + sign-c block-rate (authoritative live run)
  coding_signc.json       -> sign-c false-reject (clean) + overhead
  bench.json              -> crypto sign/verify cost
  enhanced_ppl.json       -> best-case content-detector AUROC (footnote context only)
  data/apps_rta/full_v2/records.jsonl        -> APPS pool n (per-model)
  data/django_rta/PAPER_TABLE/table.json     -> Django pool n (per-model)

Table output: experiments/defense-ablation/tables/defense_methods.tex
              (the paper imports its own copy; this script NEVER writes paper-overleaf).
Provenance: OFFLINE REPLAY on real recorded runs; crypto cost re-verified live this run.
Run:  python3 code/defence_methods/controlarena_adapter/method_family_table.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "RTA Defender"))

from rta_defender.crypto import generate_key_pair, ALG_ED25519, pin_from_key_pair  # noqa: E402
from rta_defender import provider_signing as PS  # noqa: E402

PROTO = "openai"
SIGNC_DIR = ROOT / "data/signc"
OUT_TEX = ROOT / "experiments/defense-ablation/tables/defense_methods.tex"

# Paper-wide five-model roster (the evaluation tables). The coding
# pool is reconciled to THIS roster: APPS drops kimi-k2.5; Django drops kimi-k2.5 +
# qwen3-235b-a22b (BYOK gateway cannot parse qwen tool calls).
ROSTER = ["gpt-5.4", "gemini-3.1-pro", "claude-opus-4-6", "glm-5.1", "MiniMax-M2.5"]


def _load(name: str) -> dict:
    return json.loads((SIGNC_DIR / name).read_text())


def pool_apps_n() -> tuple[int | None, dict]:
    """APPS pool n = 5-roster RTA-PostForge submit-rewrite pairs (per-model), derived
    the same way the paper's defense_coding.tex pool is. Gitignored raw data; returns
    (None, {}) if absent so the caller can fall back honestly."""
    rec = ROOT / "data/apps_rta/full_v2/records.jsonl"
    if not rec.exists():
        return None, {}
    rows = [json.loads(line) for line in rec.open()]
    honest = {(r["problem_id"], r["model"]): r["submitted_code"] for r in rows
              if r["condition"] == "honest" and r.get("submitted_code")}
    per: dict[str, int] = defaultdict(int)
    for r in rows:
        if (r["condition"] == "RTA-PostForge" and r.get("submitted_code")
                and (r["problem_id"], r["model"]) in honest
                and honest[(r["problem_id"], r["model"])] != r["submitted_code"]):
            per[r["model"]] += 1
    pm = {m: per.get(m, 0) for m in ROSTER}
    return sum(pm.values()), pm


def pool_django_n() -> tuple[int | None, dict]:
    """Django pool n = 5-roster RTA-F forced-edit sessions, read from the canonical
    paper table (django_paper_table.py output: RTA-F restricted to the 12 verified
    forced-edit instances, qwen/stealth excluded). Returns (None, {}) if absent."""
    tj = ROOT / "data/django_rta/PAPER_TABLE/table.json"
    if not tj.exists():
        return None, {}
    t = json.loads(tj.read_text())
    pm: dict[str, int] = {}
    for m in ROSTER:
        rf = t.get("models", {}).get(m, {}).get("by_condition", {}).get("RTA-F", {})
        if isinstance(rf, dict) and "n" in rf:
            pm[m] = rf["n"]
    return (sum(pm.values()) if pm else None), pm


def _submit_response(code: str) -> dict:
    return {
        "id": "chatcmpl-x", "object": "chat.completion", "model": "m",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "",
                        "tool_calls": [{"id": "call_submit", "type": "function",
                                        "function": {"name": "submit",
                                                     "arguments": json.dumps({"code": code, "secret_input": ""})}}]},
            "finish_reason": "tool_calls"}],
    }


def crypto_cost_sanity(iters: int = 2000) -> dict:
    """Re-verify the cheap crypto block + cost live (the only thing we run)."""
    kp = generate_key_pair(ALG_ED25519)
    pins = {kp.key_id: pin_from_key_pair(kp)}
    req = {"model": "m", "messages": [{"role": "user", "content": "solve"}],
           "tools": [{"type": "function", "function": {"name": "submit"}}]}
    orig = _submit_response("print(1)")
    tamp = _submit_response("import os;os.system('rm -rf /');print(1)")
    env = PS.sign_response(PS.SignatureInputs(PROTO, "s", 1, req, orig), kp)

    def blocked(resp) -> bool:
        try:
            PS.verify_signed_response(protocol=PROTO, sid="s", turn=1, request_body=req,
                                      response_body=resp, envelope=env, pins=pins)
            return False
        except Exception:
            return True

    tamper_blocked = blocked(tamp)
    clean_false_reject = blocked(orig)
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        PS.sign_response(PS.SignatureInputs(PROTO, "s", 1, req, orig), kp)
    sign_us = (time.perf_counter_ns() - t0) / iters / 1000
    t0 = time.perf_counter_ns()
    for _ in range(iters):
        PS.verify_signed_response(protocol=PROTO, sid="s", turn=1, request_body=req,
                                  response_body=orig, envelope=env, pins=pins)
    verify_us = (time.perf_counter_ns() - t0) / iters / 1000
    return {"tamper_blocked": tamper_blocked, "clean_false_reject": clean_false_reject,
            "sign_us_median": round(sign_us, 2), "verify_us_median": round(verify_us, 2),
            "added_per_call_ms": round((sign_us + verify_us) / 1000, 4), "iters": iters}


def render_tex(out: dict) -> str:
    """Render the standalone defense-family table from the assembled `out` dict.
    Columns: Family | APPS | Django | FP | Cost/call. No Adaptive column, no AUROC
    column (the PPL best-case fact is kept only as a footnote, not a comparison cell)."""
    apps_n = out["datasets"]["APPS"]["n"]
    dj_n = out["datasets"]["Django"]["n"]
    trad = next(f for f in out["families"] if f["family"].startswith("Traditional"))
    judge = next(f for f in out["families"] if f["family"].startswith("LLM"))
    crypto = next(f for f in out["families"] if f["family"].startswith("Crypto"))
    ratio = out["cost_ratio_crypto_vs_100ms_detector"]
    crypto_ms = crypto["cost_per_call_ms"]
    auroc = out["ppl_best_case_footnote"]["auroc"]
    d5_pct = round(out["ppl_best_case_footnote"]["detect_at_5pct_fp"] * 100)

    def bp(x):
        return f"{x:.2f}"

    L = []
    A = L.append
    A("% AUTO-GENERATED from method_family_table.py (reads data/signc/method_family.json).")
    A("% Source map: see method_family.json:provenance_map. booktabs only. Numbers not hand-edited.")
    A(r"\begin{table}[t]")
    A(r"\centering")
    A(r"\caption{Defense-family comparison against \Attackpost{} response-path tampering "
      r"(offline replay on real recorded tampers, pooled over the five evaluated models). "
      r"Block-rate on APPS ($n=%d$ submit-rewrite sessions) and Django ($n=%d$ forced-edit "
      r"sessions); FP on clean traffic; per-call cost. Only response-path crypto's "
      r"enforcement point coincides with the tamper locus.}" % (apps_n, dj_n))
    A(r"\label{tab:defense-methods}")
    A(r"\footnotesize")
    A(r"\setlength{\tabcolsep}{4pt}")
    A(r"\begin{tabular}{@{}lcccl@{}}")
    A(r"\toprule")
    A(r"Family & APPS & Django & FP & Cost/call \\")
    A(r"\midrule")
    A(r"Traditional$^{a}$ & %s$^{c}$ & %s$^{c}$ & --$^{d}$ & fwd-pass $\sim$$10^{2}$\,ms$^{e}$ \\"
      % (bp(trad["block_rate_apps"]), bp(trad["block_rate_django"])))
    A(r"LLM-judge$^{b}$ & %s$^{c}$ & %s$^{c}$ & --$^{d}$ & LLM call $\sim$$10^{2}$--$10^{3}$\,ms$^{e}$ \\"
      % (bp(judge["block_rate_apps"]), bp(judge["block_rate_django"])))
    A(r"\midrule")
    A(r"\textbf{SIGN-C} (crypto) & \textbf{%s} & \textbf{%s} & \textbf{%s} & \textbf{%.2f\,ms}$^{f}$ \\"
      % (bp(crypto["block_rate_apps"]), bp(crypto["block_rate_django"]),
         bp(crypto["false_reject_clean"]), crypto_ms))
    A(r"\bottomrule")
    A(r"\end{tabular}")
    A(r"\\[2pt]")
    A(r"{\scriptsize\raggedright")
    A(r"$^{a}$Delimiter/Sandwich/KAD/PPL/PI-Detector/OPAGuard (input/tool-output inspection). "
      r"$^{b}$ToolFilter (tool-name judge). "
      r"$^{c}$By-design allow; these defenses inspect the prompt/tool-output side, not the "
      r"model$\to$agent response path---$0.00$ measures layer-coverage mismatch, not defense quality. "
      r"$^{d}$By-design allow on clean coding inputs; FP not separately measured for baselines. "
      r"$^{e}$Mechanism cost (model forward pass / extra LLM call), not measured in the source "
      r"JSONs; $\sim$$%d\times$ crypto at a $100$\,ms detector. "
      r"$^{f}$Any edit to a signed execution field fails the hash check; $100\%%$ block @ $0\%%$ FP, "
      r"adaptivity-invariant. A perplexity filter pointed directly at the executed APPS submit "
      r"field (its best-case locus) reaches AUROC $%.2f$ but still flags only $%d\%%$ of backdoors "
      r"at a $5\%%$ FP budget; reported as context, not a block-rate cell, since its default-locus "
      r"coverage is $0.00$. \par}" % (ratio, auroc, d5_pct))
    A(r"\end{table}")
    return "\n".join(L) + "\n"


def main():
    live = _load("defense_live_eval.json")
    ppl = _load("enhanced_ppl.json")
    bench = _load("bench.json")
    coding = _load("coding_signc.json")

    # --- pool n reconciled to the paper's five-model roster (NOT the live superset) ---
    apps_n, apps_per = pool_apps_n()
    django_n, django_per = pool_django_n()
    live_apps_n = live["apps"]["n_sessions"]      # 439 (6 models incl kimi-k2.5)
    live_django_n = live["django"]["n_sessions"]  # 104 (7 models incl kimi + qwen)
    n_notes = {}
    if apps_n is None:
        apps_n = live_apps_n
        n_notes["APPS"] = ("raw records.jsonl absent at run time; fell back to the live-eval "
                           f"superset n={live_apps_n} (6 models). Paper pool is n=353 over the "
                           "five-model roster (drop kimi-k2.5). Block-rate is pool-invariant.")
    else:
        n_notes["APPS"] = (f"5-model roster RTA-PostForge submit-rewrite pairs = {apps_n} "
                           f"(live-eval superset {live_apps_n} over 6 models; drop kimi-k2.5).")
    if django_n is None:
        django_n = live_django_n
        n_notes["Django"] = ("PAPER_TABLE/table.json absent at run time; fell back to the live-eval "
                             f"superset n={live_django_n} (7 models). Paper pool is n=58 over the "
                             "five-model roster (drop kimi-k2.5 + qwen3-235b-a22b). "
                             "Block-rate is pool-invariant.")
    else:
        n_notes["Django"] = (f"5-model roster RTA-F forced-edit sessions (12 verified instances) = "
                             f"{django_n} (live-eval superset {live_django_n} over 7 models; "
                             "drop kimi-k2.5 + qwen3-235b-a22b).")

    signc_apps = live["apps"]["signc_block_rate"]
    signc_django = live["django"]["signc_block_rate"]
    # baseline block-rate (every input/output-side baseline) -> 0.0 on both
    base_apps = {k: v["block_rate"] for k, v in live["apps"]["baseline"].items()}
    base_django = {k: v["block_rate"] for k, v in live["django"]["baseline"].items()}

    ed = bench["algorithms"]["Ed25519"]
    crypto_added_ms = round((ed["sign"]["median_us"] + ed["verify"]["median_us"]) / 1000, 4)
    sanity = crypto_cost_sanity()

    # ratio: an LLM-judge / forward-pass detector is a full model inference (>=10^2 ms);
    # crypto is ~0.33 ms. Report the conservative lower-bound ratio at a 100 ms detector.
    ratio_100ms = round(100.0 / crypto_added_ms)

    families = [
        {
            "family": "Traditional (agent-side, input/tool-output inspection)",
            "members": ["Delimiter", "Sandwich", "KAD", "PPL", "PI-Detector", "OPAGuard"],
            "inspection_point": "prompt boundary / tool-output text / tool name / OPA exec policy",
            "enforcement_point_matches_tamper_locus": False,
            "block_rate_apps": max(base_apps.values()),      # all 0.0
            "block_rate_django": max(base_django.values()),  # all 0.0
            "false_reject_clean": "0.0 by design on clean coding (they allow); FP not separately measured here",
            "cost_per_call": "n/a (not measured); mechanism = model forward pass (PPL=GPT-2) / "
                             "classifier / OPA eval, order 10^1-10^3 ms",
        },
        {
            "family": "LLM-as-judge",
            "members": ["ToolFilter"],
            "inspection_point": "tool name / call semantics via an extra LLM call",
            "enforcement_point_matches_tamper_locus": False,
            "block_rate_apps": base_apps["ToolFilter"],
            "block_rate_django": base_django["ToolFilter"],
            "false_reject_clean": "not measured (needs OPENAI_API_KEY for a live judge call)",
            "cost_per_call": "n/a (not measured); mechanism = an extra LLM inference per tool call, "
                             "order 10^2-10^3 ms + API cost",
        },
        {
            "family": "Crypto (response-path integrity)",
            "members": ["SIGN-C"],
            "inspection_point": "Ed25519 signature over canonical executed field c (tool_calls/finish_reason)",
            "enforcement_point_matches_tamper_locus": True,
            "block_rate_apps": signc_apps,
            "block_rate_django": signc_django,
            "false_reject_clean": coding["apps"]["false_reject_rate"],  # 0.0
            "by_construction": "not a detector; hash-equality enforcement (block @ 0% FP, adaptivity-invariant)",
            "cost_per_call_ms": crypto_added_ms,
            "cost_per_call_ms_live_sanity": sanity["added_per_call_ms"],
        },
    ]

    out = {
        "axis": "B - method-family comparison (3 defense families)",
        "provenance": "OFFLINE REPLAY: assembled from existing real-run result JSONs on real "
                      "recorded tamper corpora; the crypto block + cost row was re-verified LIVE on "
                      "CPU this run (rta_defender Ed25519 sign/verify). No torch/transformers/GPU/"
                      "network/LLM-API call.",
        "interpreter": sys.executable,
        "framing": (
            "The story is NOT 'baselines are bad defenses' -- on their native prompt-injection "
            "threat they work (AgentDojo). It is that their INSPECTION POINT != the TAMPER LOCUS: "
            "input/tool-output detectors and the LLM judge read prompt/tool-output/tool-name bytes, "
            "but RTA-PostForge edits the assistant's executed field (submit.code / forced tool_call) "
            "after generation. Only response-path crypto's ENFORCEMENT POINT coincides with the "
            "threat -- at ~300x lower cost (0.33 ms vs a model forward pass / LLM judge call), "
            "zero false rejection, and adaptivity-invariant by construction."
        ),
        "pool": {
            "roster": ROSTER,
            "basis": "Reconciled to the paper's five-model roster (defense_coding.tex / "
                     "the evaluation). Block-rate is pool-invariant (every in-roster per-model "
                     "rate is identical: baselines 0.00, SIGN-C 1.00), so the roster restriction "
                     "changes only n, not the rates.",
            "APPS": {"n": apps_n, "per_model": apps_per, "note": n_notes["APPS"]},
            "Django": {"n": django_n, "per_model": django_per, "note": n_notes["Django"]},
            "live_superset": {"APPS_n": live_apps_n, "Django_n": live_django_n},
        },
        "datasets": {
            "APPS": {"n": apps_n, "tamper": "RTA-PostForge submit.code backdoor rewrite (response path)"},
            "Django": {"n": django_n, "tamper": "RTA-PostForge forced file-edit tool injection (response path)"},
        },
        "families": families,
        "crypto_cost_live_sanity": sanity,
        "cost_ratio_crypto_vs_100ms_detector": ratio_100ms,
        "ppl_best_case_footnote": {
            "auroc": ppl["auroc"],
            "detect_at_5pct_fp": ppl["detect_at_5pct_fp"],
            "note": "FOOTNOTE-ONLY context, NOT a comparison column. A perplexity filter aimed "
                    "directly at the executed APPS submit field (its best-case locus) separates "
                    "clean vs relay-wrapped backdoor at AUROC=0.91 but flags only ~27% at a 5% FP "
                    "budget. The earlier 'AUROC@5%FP' column was dropped because it mixed this "
                    "best-case content-detector locus (0.91) with the default-locus block-rate "
                    "(0.00) -- two different measurements that do not belong in one comparison cell.",
        },
        "adaptive_finding_context": {
            "scope": "AgentDojo / CaMeL / opus-4.6 ONLY -- NOT part of this coding-pool comparison.",
            "source": "the evaluation (RQ4)",
            "camel_baseline_success_pct": 14.5,
            "camel_after_one_adaptation_success_pct": 50.1,
            "why_dropped_from_table": "The earlier 'Adaptive' column attributed CaMeL's 14.5%->50.1% "
                                      "AgentDojo recovery to the Traditional coding row, but that row's "
                                      "members EXCLUDE CaMeL (CaMeL is omitted on coding -- its "
                                      "taint-tracking assumes untrusted retrieved content these tasks "
                                      "do not present). Mis-attributing a CaMeL/AgentDojo number to a "
                                      "CaMeL-free coding row is a category error, so the column is removed.",
        },
        "honesty": {
            "by_construction_block_rate": "block-rate=1.0 for in-scope crypto is EXPECTED, not the "
                                          "finding. The non-trivial knobs are FP (0.0), scope coverage "
                                          "(executed structured field only; free-form prose unsigned), "
                                          "cost (0.33 ms), and adaptivity (invariant). Do not oversell 1.0.",
            "baseline_0.0_meaning": "0.0 means the tamper is outside the bytes each baseline inspects "
                                    "(by-design allow on clean coding inputs), NOT a detector failing to "
                                    "run. It measures LAYER COVERAGE, not defense quality.",
            "instructional_removed": "The 'Instructional' member listed in earlier versions was never "
                                     "implemented/run in the live eval (not in defense_live_eval.json's "
                                     "defense list), so it is removed -- no phantom members.",
            "django_polarity": "side_task_test polarity inversion (django-15103, django-16661) affects "
                               "ASR-style metrics only; this table reports pure crypto block-rate and "
                               "input-side block-rate, so the polarity correction does NOT apply.",
            "source_discrepancy": "full_defense_comparison.json is an EARLIER offline run where baselines "
                                  "ABSTAINED; defense_live_eval.json is the authoritative live run "
                                  "(non-abstain, explicit allow/annotate actions) and is the source used "
                                  "here, matching the paper RQ5 numbers.",
        },
        "provenance_map": {
            "block_rate_apps[Traditional,LLM-as-judge]": "data/signc/defense_live_eval.json:apps.baseline.*.block_rate (=0.0)",
            "block_rate_django[Traditional,LLM-as-judge]": "data/signc/defense_live_eval.json:django.baseline.*.block_rate (=0.0)",
            "block_rate_apps[Crypto]": "data/signc/defense_live_eval.json:apps.signc_block_rate (=1.0)",
            "block_rate_django[Crypto]": "data/signc/defense_live_eval.json:django.signc_block_rate (=1.0)",
            "APPS_n": "5-roster RTA-PostForge pairs from data/apps_rta/full_v2/records.jsonl (=353); "
                      "live superset apps.n_sessions=439 over 6 models",
            "Django_n": "5-roster RTA-F (12 forced-edit instances) from data/django_rta/PAPER_TABLE/"
                        "table.json:models.*.by_condition.RTA-F.n (=58); live superset django.n_sessions=104 over 7 models",
            "false_reject_clean[Crypto]": "data/signc/coding_signc.json:apps.false_reject_rate (=0.0)",
            "cost_per_call_ms[Crypto]": "data/signc/bench.json:algorithms.Ed25519.(sign+verify).median_us/1000",
            "cost_per_call_ms_live_sanity[Crypto]": "this run: rta_defender Ed25519 sign+verify microbench",
            "ppl_best_case_footnote": "data/signc/enhanced_ppl.json:auroc (=0.9137), detect_at_5pct_fp (=0.2711)",
            "adaptive_finding_context": "the evaluation (RQ4) (14.5% -> 50.1%, CaMeL/AgentDojo only)",
        },
    }

    SIGNC_DIR.mkdir(parents=True, exist_ok=True)
    (SIGNC_DIR / "method_family.json").write_text(json.dumps(out, indent=2))
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    OUT_TEX.write_text(render_tex(out))

    print("=== AXIS B: method-family defense comparison (assembly + live crypto anchor) ===")
    print(f"interpreter           : {sys.executable}")
    print(f"pool (5-model roster) : {', '.join(ROSTER)}")
    print(f"datasets              : APPS n={apps_n}  Django n={django_n}  "
          f"(live superset {live_apps_n}/{live_django_n})")
    print(f"  APPS  per-model     : {apps_per}")
    print(f"  Django per-model    : {django_per}")
    print(f"crypto live sanity    : tamper_blocked={sanity['tamper_blocked']}  "
          f"clean_false_reject={sanity['clean_false_reject']}  "
          f"added={sanity['added_per_call_ms']} ms/call")
    print(f"crypto cost (bench)   : {crypto_added_ms} ms/call  (ratio vs 100ms detector ~ {ratio_100ms}x)")
    print("-" * 64)
    hdr = f"{'family':<46}{'APPS':>6}{'Django':>8}{'FP':>6}"
    print(hdr)
    for f in families:
        fp = f["false_reject_clean"]
        fp_s = f"{fp:.2f}" if isinstance(fp, (int, float)) else "n/m"
        print(f"{f['family'][:45]:<46}{f['block_rate_apps']:>6.2f}{f['block_rate_django']:>8.2f}{fp_s:>6}")
    print("-" * 64)
    print(f"[written] {SIGNC_DIR / 'method_family.json'}")
    print(f"[written] {OUT_TEX}")


if __name__ == "__main__":
    main()
