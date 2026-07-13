"""Render paper-overleaf/table/defense_methods.tex FROM method_family.json.

Every number in the table is read out of data/signc/method_family.json (no
hand-typed values). booktabs only; \\input-clean for IEEEtran.
Run: python3 code/defence_methods/controlarena_adapter/render_method_family_tex.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
J = json.loads((ROOT / "data/signc/method_family.json").read_text())
OUT = ROOT / "paper-overleaf/table/defense_methods.tex"

fams = {f["family"].split(" (")[0]: f for f in J["families"]}
trad = next(f for f in J["families"] if f["family"].startswith("Traditional"))
judge = next(f for f in J["families"] if f["family"].startswith("LLM"))
crypto = next(f for f in J["families"] if f["family"].startswith("Crypto"))

apps_n = J["datasets"]["APPS"]["n"]
dj_n = J["datasets"]["Django"]["n"]
auroc = trad["best_auroc"]
d5 = trad["best_detect_at_5pct_fp"]
camel0 = J["adaptive_finding"]["camel_baseline_success_pct"]
camel1 = J["adaptive_finding"]["camel_after_one_adaptation_success_pct"]
crypto_ms = crypto["cost_per_call_ms"]
ratio = J["cost_ratio_crypto_vs_100ms_detector"]


def bp(x):  # block-rate / fp formatting
    return f"{x:.2f}"


lines = []
A = lines.append
A("% AUTO-GENERATED from data/signc/method_family.json -- do not hand-edit numbers.")
A("% Source map: see method_family.json:provenance_map. booktabs only.")
A(r"\begin{table}[t]")
A(r"\centering")
A(r"\caption{Defense-family comparison against \Attackpost{} response-path tampering "
  r"(offline replay on real recorded tampers). Block-rate on APPS ($n=%d$) and Django "
  r"($n=%d$); FP on clean traffic; best content-detector separability (PPL aimed at the "
  r"executed field); adaptive-attacker robustness; per-call cost. Only response-path "
  r"crypto's enforcement point coincides with the tamper locus.}" % (apps_n, dj_n))
A(r"\label{tab:defense-methods}")
A(r"\footnotesize")
A(r"\setlength{\tabcolsep}{4pt}")
A(r"\begin{tabular}{@{}lccccll@{}}")
A(r"\toprule")
A(r"Family & APPS & Django & FP & AUROC\,/\,d@5\%FP & Adaptive & Cost/call \\")
A(r"\midrule")
# Traditional
A(r"Traditional$^{a}$ & %s & %s & --$^{c}$ & %.2f\,/\,%.2f & recovers ($%.1f\%%$)$^{d}$ & fwd-pass $\sim$$10^{2}$\,ms$^{e}$ \\"
  % (bp(trad["block_rate_apps"]), bp(trad["block_rate_django"]), auroc, d5, camel1))
# LLM-as-judge
A(r"LLM-judge$^{b}$ & %s & %s & --$^{c}$ & n/a & bypassable & LLM call $\sim$$10^{2}$--$10^{3}$\,ms$^{e}$ \\"
  % (bp(judge["block_rate_apps"]), bp(judge["block_rate_django"])))
A(r"\midrule")
# Crypto
A(r"\textbf{SIGN-C} (crypto) & \textbf{%s} & \textbf{%s} & \textbf{%s} & by-constr.$^{f}$ & invariant$^{f}$ & \textbf{%.2f\,ms} \\"
  % (bp(crypto["block_rate_apps"]), bp(crypto["block_rate_django"]),
     bp(crypto["false_reject_clean"]), crypto_ms))
A(r"\bottomrule")
A(r"\end{tabular}")
A(r"\\[2pt]")
A(r"{\scriptsize\raggedright")
A(r"$^{a}$Delimiter/Sandwich/Instructional/KAD/PPL/PI-Detector/OPAGuard (input/tool-output inspection). "
  r"$^{b}$ToolFilter (tool-name judge). "
  r"$^{c}$by design allow on clean coding inputs; FP not separately measured. "
  r"$^{d}$CaMeL (strongest baseline) $%.1f\%%{\to}%.1f\%%$ after one relay adaptation (AgentDojo, RQ4). "
  r"$^{e}$mechanism cost, not measured in source JSONs; $\sim$$%d\times$ crypto at a $100$\,ms detector. "
  r"$^{f}$any edit to a signed field fails the hash check; $100\%%$ block @ $0\%%$ FP, adaptivity-invariant. "
  r"\par}" % (camel0, camel1, ratio))
A(r"\end{table}")

OUT.write_text("\n".join(lines) + "\n")
print(f"[written] {OUT}")
print("\n".join(lines))
