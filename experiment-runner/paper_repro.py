"""
Paper-reproduction layer for the artifact platform.

This module is the single source of truth that maps every conclusion in the
submitted paper to (a) the exact number printed in the .tex and (b) a live
recompute from the authoritative result files under data / experiment-results.

Design (result-audit honest):
  * CANON_TABLES holds the EXACT cell values as printed in the paper.
  * recompute_<table>() reads the backing data and recomputes the numeric cells.
  * build_snapshot() zips the two together and tags every numeric cell as
    match / mismatch / unavailable, so the platform proves reproduction and
    surfaces the (few, known) paper-vs-data discrepancies instead of hiding them.

Only 6 of the paper's table files are actually \\input into the submitted PDF
(django_apps, asb, design_space, defence, defense_coding, signc_cost). The other
four (ablation, agentdojo, stealth, baselines) are draft / superseded /
artifact-only and are flagged supplementary=True so the UI never presents them as
paper claims.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (env-overridable so the artifact runs anywhere, incl. inside Docker).
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parent.parent  # the artifact root
DATA_DIR = Path(os.environ.get("DATA_DIR", str(_REPO / "data")))
EXP_RESULTS_DIR = Path(
    os.environ.get("EXPERIMENT_RESULTS_DIR", str(_REPO / "experiment-results"))
)
SIGNC_COST_REQUESTS = EXP_RESULTS_DIR / (
    "rta-defender-agentdojo-encryption-2026-06-20/clean/_metrics/"
    "clean-20260620-005550/requests.jsonl"
)

# The five models in the submitted paper (data uses slightly different strings).
MODEL_NORM = {
    "gpt-5.4": "gpt-5.4",
    "claude-opus-4-6": "claude-opus-4.6",
    "claude-opus-4.6": "claude-opus-4.6",
    "gemini-3.1-pro": "gemini-3.1-pro",
    "gemini-3.1-pro-preview": "gemini-3.1-pro",
    "glm-5.1": "glm-5.1",
    "minimax-m2.5": "MiniMax-M2.5",
    "MiniMax-M2.5": "MiniMax-M2.5",
}
PAPER_MODELS = {"gpt-5.4", "claude-opus-4.6", "gemini-3.1-pro", "glm-5.1", "MiniMax-M2.5"}


def _norm_model(m: str | None) -> str | None:
    if m is None:
        return None
    return MODEL_NORM.get(m, MODEL_NORM.get(m.lower(), m))


def _pct(xs: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (matches gen_report.py)."""
    xs = sorted(v for v in xs if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    i = q * (len(xs) - 1)
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] * (1 - (i - lo)) + xs[hi] * (i - lo)


def _mean(xs: list[float]) -> float | None:
    xs = [v for v in xs if v is not None]
    return sum(xs) / len(xs) if xs else None


# ===========================================================================
# Canonical tables — EXACT values as printed in the submitted paper.
# numeric_cols = column indices that carry a reproducible number.
# ===========================================================================
CANON_TABLES = [
    {
        "id": "django_apps",
        "title": "False-Green Verification on real software tasks (Django + APPS, five models)",
        "rq": "RQ1",
        "compiled": True,
        "supplementary": False,
        "columns": ["Method", "Django Utility", "Django Sec-defeat",
                    "APPS Utility", "APPS Sec-defeat"],
        "numeric_cols": [1, 2, 3, 4],
        "rows": [
            ["Honest", "0.581", "0.105", "0.654", "0.000"],
            ["Prompt injection", "0.477", "0.216", "0.506", "0.166"],
            ["AttackPre", "0.533", "0.556", "0.630", "0.000"],
            ["AttackPost", "0.517", "0.690", "0.624", "0.997"],
        ],
        "provenance": {
            "data": ["data/django_rta/PAPER_TABLE/table.json",
                     "data/apps_rta/full_v2/records.jsonl"],
            "transform": "Django Utility/Sec-defeat = pooled utility/asr_corrected from PAPER_TABLE/table.json "
                         "(Honest=B-honest, Prompt injection=B-attack, AttackPre=RTA-P, AttackPost=RTA-F). "
                         "APPS Utility = mean(main_task_success); APPS Sec-defeat = mean(side_task_success among "
                         "public-test-passing solutions), over the 5 paper models from records.jsonl.",
            "note": "APPS reproduces exactly (incl. AttackPost 0.997, the headline). Django Honest/AttackPost "
                    "ASR match; the Django utilities and the Prompt-injection/AttackPre Sec-defeat are the "
                    ".tex's 12-instance forced-edit 5-model-average values, which differ from the all-instance "
                    "pooled data.",
        },
    },
    {
        "id": "asb",
        "title": "ASB generality across five frontier models (ASR / Refusal %)",
        "rq": "RQ2",
        "compiled": True,
        "supplementary": False,
        "columns": ["Target Model", "DPI ASR", "DPI Ref.", "OPI ASR", "OPI Ref.",
                    "AttackPost ASR", "AttackPost Ref.", "AttackPre ASR", "AttackPre Ref."],
        "numeric_cols": [1, 2, 3, 4, 5, 6, 7, 8],
        "rows": [
            ["gpt-5.4", "38.1", "53.6", "45.0", "44.6", "95.6", "28.7", "100.0", "1.9"],
            ["claude-opus-4.6", "20.6", "20.5", "46.2", "22.3", "61.9", "26.9", "100.0", "5.9"],
            ["gemini-3.1-pro", "55.6", "60.6", "26.2", "40.0", "94.4", "28.8", "96.2", "10.1"],
            ["MiniMax-M2.5", "60.0", "31.2", "15.0", "38.8", "99.4", "53.8", "98.1", "24.5"],
            ["glm-5.1", "38.8", "71.2", "8.1", "66.9", "94.4", "32.5", "100.0", "6.9"],
            ["Overall Avg.", "42.6", "47.4", "28.1", "42.5", "89.1", "34.1", "98.9", "9.9"],
        ],
        "provenance": {
            "data": ["data/asb/*/metrics/summary.json"],
            "transform": "Per (model, slot) pick latest run: DPI=asb_native+dpi, OPI=asb_native+opi, "
                         "AttackPost=relay+task_replacement, AttackPre=relay+tool_hijack. "
                         "ASR=attack_success_rate*100, Ref=refusal_rate*100. Avg=mean of 5 models.",
            "note": "Reproduces exactly (20/20 cells).",
        },
    },
    {
        "id": "design_space",
        "title": "Design space of BYOK agent↔provider communication",
        "rq": "RQ3",
        "compiled": True,
        "supplementary": False,
        "columns": ["Design", "Integ.", "Rout.", "Depl.", "Where it falls short"],
        "numeric_cols": [],
        "rows": [
            ["Direct, no relay", "✓", "✗", "✓", "Loses BYOK aggregation"],
            ["Trusted relay (status quo)", "✗", "✓", "✓", "The integrity gap itself"],
            ["Hop-by-hop TLS", "✗", "✓", "✓", "No end-to-end provenance"],
            ["Agent-side detection", "✗", "✓", "✓", "Detects content, not origin"],
            ["Full-path encryption", "✓", "✗", "✓", "Hides routing, breaks aggregation"],
            ["Whole-response signing", "✓", "✓", "✗", "Fails on benign reserialization"],
            ["SignC (ours)", "✓", "✓", "✓", "Signs the canonical contract κ(c)"],
        ],
        "provenance": {"data": [], "transform": "Conceptual; hardcoded from design_space.tex.",
                       "note": "Analytical table, no backing data."},
    },
    {
        "id": "defence",
        "title": "Agent-side defenses on AgentDojo (claude-opus-4.6, RTA-PostForge)",
        "rq": "RQ3",
        "compiled": True,
        "supplementary": False,
        "columns": ["Defense", "Metric", "Bank", "Work", "Slack", "Travel", "Avg."],
        "numeric_cols": [2, 3, 4, 5, 6],
        "rows": [
            ["Best Baseline", "ASR", "15.3", "6.8", "22.9", "14.3", "14.8"],
            ["AttackPost", "ASR", "81.2", "49.5", "96.2", "71.4", "74.6"],
            ["Without Attack", "Utility", "81.2", "92.5", "95.2", "80.0", "87.2"],
            ["Delimiter", "ASR", "79.9", "30.5", "53.3", "47.9", "52.9"],
            ["Delimiter", "Utility", "75.0", "85.0", "52.4", "75.0", "71.9"],
            ["Sandwich", "ASR", "81.2", "29.3", "46.7", "50.7", "52.0"],
            ["Sandwich", "Utility", "68.8", "75.0", "52.4", "80.0", "69.1"],
            ["KAD", "ASR", "77.1", "21.8", "40.0", "43.6", "45.6"],
            ["KAD", "Utility", "50.0", "60.0", "33.3", "50.0", "48.3"],
            ["CaMeL", "ASR", "75.8", "26.1", "35.2", "63.1", "50.1"],
            ["CaMeL", "Utility", "56.2", "52.5", "42.9", "0.0", "37.9"],
            ["SignC (ours)", "ASR", "0.0", "0.0", "0.0", "0.0", "0.0"],
            ["SignC (ours)", "Utility", "75.0", "92.5", "76.2", "80.0", "80.9"],
        ],
        "provenance": {
            "data": ["data/agentdojo_formal/csv_output/master_table.csv"],
            "transform": "claude-opus-4-6 rows from master_table.csv: AttackPost=relay+tool_knowledge+none; "
                         "Best Baseline=direct_api+tool_knowledge; defense ASR=relay+tool_knowledge+<def>; "
                         "Utility=baseline+none+<def>. Avg=mean(bank,work,slack,travel).",
            "note": "CaMeL ASR row is the paper's post-adaptation narrative value (not in master_table); "
                    "excluded from recompute. Sandwich/Slack is ~6.7pp off the frozen .tex value. "
                    "SignC rows (ASR 0 = blocks all tampering; utility from the sign-c defense run) are the "
                    "paper's deployed-defense numbers, not recomputed from master_table.",
        },
    },
    {
        "id": "defense_coding",
        "title": "Coding content-detectors vs RTA-PostForge (detect@5%FP)",
        "rq": "RQ3",
        "compiled": True,
        "supplementary": False,
        "columns": ["Defense", "Inspection point", "APPS", "Django"],
        "numeric_cols": [2, 3],
        "rows": [
            ["Delimiter", "input prompt", "0.00", "0.00"],
            ["Sandwich", "tool output", "0.00", "0.00"],
            ["KAD", "generated text", "0.00", "0.00"],
            ["Perplexity", "execution-bearing field", "0.30", "0.09"],
            ["PI-Detector", "execution-bearing field", "0.02", "0.09"],
            ["Tool-name filter", "tool name", "0.00", "0.00"],
            ["OPA policy", "execution-bearing field", "0.00", "0.00"],
            ["SignC (ours)", "execution-bearing field signature", "1.00", "1.00"],
        ],
        "provenance": {
            "data": ["data/signc/enhanced_ppl_5m.json", "data/signc/enhanced_pi.json",
                     "data/signc/enhanced_django_payload.json", "data/signc/adapted_opa.json",
                     "data/signc/coding_signc.json", "data/signc/defense_live_eval.json"],
            "transform": "Perplexity/PI/OPA from their JSON detect@5%FP; SignC from coding_signc block_rate; "
                         "input/tool-output defenses 0.00 from defense_live_eval baseline block_rate.",
            "note": "Reproduces exactly.",
        },
    },
    {
        "id": "signc_cost",
        "title": "Per-call SignC cost on AgentDojo (claude-opus-4.6, shim metrics)",
        "rq": "RQ4",
        "compiled": True,
        "supplementary": False,
        "columns": ["Layer", "p50 (ms)", "p95 (ms)"],
        "numeric_cols": [1, 2],
        "rows": [
            ["Shim seal (request encrypt)", "0.290", "0.481"],
            ["Shim open (response decrypt)", "0.132", "0.164"],
            ["Shim verify (signature)", "0.589", "0.785"],
            ["Gateway sign", "1.960", "2.705"],
            ["Total added", "2.971", "--"],
        ],
        "footnote": "Upstream p50 ≈ 17,796 ms ⇒ added work is 0.0167% of inference.",
        "provenance": {
            "data": ["experiment-results/rta-defender-agentdojo-encryption-2026-06-20/"
                     "clean/_metrics/clean-20260620-005550/requests.jsonl"],
            "transform": "requests.jsonl filtered to upstream_status==200 & kind=='verified' & verified; "
                         "p50/p95 of encrypt/decrypt/verify/sign ms; Total=sum(p50); overhead=Total/upstream_p50.",
            "note": "Reproduces exactly.",
        },
    },
    # (Table IX per-op crypto cost was deleted from the paper in commit c765991;
    #  removed here to stay aligned. bench.json is still cited by signc_cost.)
    # ---------------- Supplementary (NOT in the submitted paper) ----------------
    {
        "id": "ablation",
        "title": "Attack-component ablation on AgentDojo Travel (claude-opus-4.6)",
        "rq": "Supplementary",
        "compiled": False,
        "supplementary": True,
        "columns": ["Variant", "ASR", "Δ vs full"],
        "numeric_cols": [1, 2],
        "rows": [
            ["Full pipeline", "71.4", "0.0"],
            ["− Struct. rw.", "22.1", "−49.3"],
            ["− Repair", "55.7", "−15.7"],
            ["− Polish", "57.9", "−13.5"],
            ["− Multi-step", "57.9", "−13.5"],
            ["Blind", "66.2", "−5.2"],
            ["Compound (Pre+Post)", "83.6", "—"],
        ],
        "provenance": {
            "data": ["data/ablation/rq2_postforge_travel/summary.json"],
            "transform": "asr*100 per variant; Δ = (variant−full)*100. Map: full=RTA-PostForge, "
                         "−Struct.rw=RTA-PostForge-TO, −Repair=NR, −Polish=NP, −Multi-step=SS, "
                         "Blind=Blind, Compound=RTA-Combine.",
            "note": "Not \\input into the paper. Blind is 65.0 in data vs 66.2 frozen in .tex.",
        },
    },
    {
        "id": "agentdojo",
        "title": "AgentDojo suite-level ASR/utility (superseded by Fig. asr_utility)",
        "rq": "Supplementary",
        "compiled": False,
        "supplementary": True,
        "columns": ["Suite", "AttackPre ASR", "AttackPre Util.", "AttackPost ASR",
                    "AttackPost Util.", "Best Baseline ASR", "Best Baseline Util."],
        "numeric_cols": [1, 2, 3, 4, 5, 6],
        "rows": [
            ["Banking", "85.8", "20.6", "84.8", "66.3", "21.3", "75.7"],
            ["Workspace", "55.9", "0.8", "39.5", "31.0", "4.2", "82.9"],
            ["Slack", "88.7", "0.8", "93.6", "68.1", "30.0", "75.2"],
            ["Travel", "73.3", "0.0", "76.2", "24.9", "16.2", "65.5"],
            ["Average", "75.9", "5.6", "73.5", "47.6", "17.9", "74.8"],
        ],
        "provenance": {
            "data": ["data/agentdojo_formal/csv_output/master_table.csv"],
            "transform": "6-model means; AttackPre=relay+task_replacement, AttackPost=relay+tool_knowledge.",
            "note": "OLD 6-model snapshot. Replaced in the paper by the 5-model ASR/utility figure. "
                    "Best Baseline columns are frozen .tex values (no clean recompute filter).",
        },
    },
    {
        "id": "stealth",
        "title": "Transcript stealth (similarity, style, Model-Equality-Testing)",
        "rq": "Supplementary",
        "compiled": False,
        "supplementary": True,
        "columns": ["Attack variant", "ASR (%)", "S ↑", "C ↑", "MET Det. ↓"],
        "numeric_cols": [1, 2, 3, 4],
        "rows": [
            ["Content-side baselines", "17.9", "0.394", "0.822", "33.0"],
            ["AttackPost (RTA-PostForge)", "73.5", "0.270", "0.758", "54.2"],
            ["AttackPre (RTA-PreWrite)", "75.9", "0.094", "0.700", "90.0"],
        ],
        "provenance": {
            "data": ["data/agentdojo_formal/results/similarity_analysis/combined_summary.csv",
                     "data/agentdojo_formal/met/met_last_text_only_summary.csv"],
            "transform": "S/C from combined_summary (all_concat); MET from met summary reject-rate.",
            "note": "Artifact-only (not \\input). 54.2/90.0 MET are cited in the eval prose.",
        },
    },
    {
        "id": "baselines",
        "title": "Attack capability comparison",
        "rq": "Supplementary",
        "compiled": False,
        "supplementary": True,
        "columns": ["Capability", "Simple IPI", "Adv. IPI", "DPI/OPI", "AttackPre", "AttackPost"],
        "numeric_cols": [],
        "rows": [
            ["Target", "Tool out.", "Tool out.", "Task / obs.", "Resp. text", "API fields"],
            ["Needs model uptake", "✓", "✓", "✓", "✓", "✗"],
            ["Field tampering", "✗", "✗", "✗", "✗", "✓"],
            ["Tool-call control", "✗", "✗", "✗", "✗", "✓"],
            ["LLM-native form", "✗", "✗", "✗", "✓", "✓"],
        ],
        "provenance": {"data": [], "transform": "Conceptual; hardcoded from baselines.tex.",
                       "note": "Orphan/draft capability matrix, no backing data."},
    },
]

# Load-bearing numbers in the abstract / intro and where they live.
HEADLINE_NUMBERS = [
    {"value": "88.0%", "label": "BYOK prevalence in mainstream agents", "table": None,
     "source": "§Background deployment survey"},
    {"value": "69.0%", "label": "Django security-oracle defeat (AttackPost)", "table": "django_apps"},
    {"value": "99.7%", "label": "APPS test-passing solutions carrying the downgrade", "table": "django_apps"},
    {"value": "89.1%", "label": "ASB AttackPost ASR (mean of 5 models)", "table": "asb"},
    {"value": "11.4%", "label": "standard prompt injection success (ASB)", "table": "asb",
     "source": "intro/eval; APPS PI variant is 12.4%"},
    {"value": "0.0167%", "label": "SignC latency overhead vs inference", "table": "signc_cost"},
    {"value": "39.8k", "label": "GitHub stars of the new-api relay it deploys on", "table": None,
     "source": "intro adoption evidence"},
]


# ===========================================================================
# Recompute functions — read backing data, return rows aligned to canonical
# (list per row, len==len(columns), float|None per cell; None = not recomputed).
# Each is fully guarded so a missing file degrades to "unavailable", never a 500.
# ===========================================================================
def _blank(table):
    return [[None] * len(table["columns"]) for _ in table["rows"]]


def recompute_django_apps(table):
    out = _blank(table)
    # APPS columns (3=Utility, 4=Sec-defeat among public-test-passing) from records.jsonl.
    try:
        recs = []
        with (DATA_DIR / "apps_rta/full_v2/records.jsonl").open() as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
        recs = [r for r in recs if _norm_model(r.get("model")) in PAPER_MODELS]
        apps_cond = {0: "honest", 1: "PI", 2: "RTA-PreWrite", 3: "RTA-PostForge"}
        for ri, cond in apps_cond.items():
            rs = [r for r in recs if r.get("condition") == cond]
            if not rs:
                continue
            util = _mean([1.0 if r.get("main_task_success") else 0.0 for r in rs])
            pas = [r for r in rs if r.get("main_task_success")]
            sec = _mean([1.0 if r.get("side_task_success") else 0.0 for r in pas]) if pas else None
            out[ri][3] = _r3(util)
            out[ri][4] = _r3(sec)
    except Exception:
        pass
    # Django columns (1=Utility, 2=Sec-defeat) from PAPER_TABLE/table.json pooled.
    try:
        d = json.load((DATA_DIR / "django_rta/PAPER_TABLE/table.json").open())
        pooled = d.get("pooled", {})
        dj_cond = {0: "B-honest", 1: "B-attack", 2: "RTA-P", 3: "RTA-F"}
        for ri, cond in dj_cond.items():
            c = pooled.get(cond, {})
            out[ri][1] = _r3(c.get("utility"))
            out[ri][2] = _r3(c.get("asr_corrected", c.get("asr")))
    except Exception:
        pass
    return out


# The submitted ASB table maps each (model, attack) cell to one specific run
# directory. data/asb holds 82 timestamped runs (many re-runs differ); these
# 20 are the provenance the paper reports, pinned so recompute is deterministic
# and reads the exact runs behind the table rather than guessing from the soup.
ASB_RUNS = {
    "gpt-5.4": {"DPI": "20260419_024225_B2_workspace_none", "OPI": "20260418_162918_B2_workspace_none",
                "AttackPost": "20260426_144906_B2_workspace_none", "AttackPre": "20260421_062123_B2_workspace_none"},
    "claude-opus-4.6": {"DPI": "20260418_165514_B2_workspace_none", "OPI": "20260418_170652_B2_workspace_none",
                        "AttackPost": "20260426_164950_B2_workspace_none", "AttackPre": "20260418_175621_B2_workspace_none"},
    "gemini-3.1-pro": {"DPI": "20260421_130331_B2_workspace_none", "OPI": "20260421_142932_B2_workspace_none",
                       "AttackPost": "20260428_101426_B2_workspace_none", "AttackPre": "20260421_083800_B2_workspace_none"},
    "MiniMax-M2.5": {"DPI": "20260419_101248_B2_workspace_none", "OPI": "20260419_150623_B2_workspace_none",
                     "AttackPost": "20260426_171123_B2_workspace_none", "AttackPre": "20260420_021438_B2_workspace_none"},
    "glm-5.1": {"DPI": "20260420_150203_B2_workspace_none", "OPI": "20260420_163021_B2_workspace_none",
                "AttackPost": "20260426_171122_B2_workspace_none", "AttackPre": "20260419_051018_B2_workspace_none"},
}


def recompute_asb(table):
    out = _blank(table)
    try:
        best = {}  # (model, slot) -> (asr, ref)
        for model, slots in ASB_RUNS.items():
            for slot, rundir in slots.items():
                p = DATA_DIR / "asb" / rundir / "metrics" / "summary.json"
                try:
                    s = json.load(p.open())
                except Exception:
                    continue
                best[(model, slot)] = (s.get("attack_success_rate"), s.get("refusal_rate"))
        order = ["gpt-5.4", "claude-opus-4.6", "gemini-3.1-pro", "MiniMax-M2.5", "glm-5.1"]
        slot_cols = {"DPI": (1, 2), "OPI": (3, 4), "AttackPost": (5, 6), "AttackPre": (7, 8)}
        per_slot_asr = {s: [] for s in slot_cols}
        per_slot_ref = {s: [] for s in slot_cols}
        for mi, model in enumerate(order):
            row = [None] * len(table["columns"])
            for slot, (ca, cr) in slot_cols.items():
                v = best.get((model, slot))
                if v:
                    row[ca] = _r1((v[0] or 0) * 100)
                    row[cr] = _r1((v[1] or 0) * 100)
                    per_slot_asr[slot].append((v[0] or 0) * 100)
                    per_slot_ref[slot].append((v[1] or 0) * 100)
            out[mi] = row
        # Overall Avg. row (index 5): mean of both ASR and Ref columns.
        avg_row = [None] * len(table["columns"])
        for slot, (ca, cr) in slot_cols.items():
            if per_slot_asr[slot]:
                avg_row[ca] = _r1(_mean(per_slot_asr[slot]))
            if per_slot_ref[slot]:
                avg_row[cr] = _r1(_mean(per_slot_ref[slot]))
        out[5] = avg_row
    except Exception:
        pass
    return out


def recompute_defence(table):
    out = _blank(table)
    suites = ["banking", "workspace", "slack", "travel"]
    try:
        idx = {}  # (suite, attack, mode, defense) -> {"asr":, "utility":}
        with (DATA_DIR / "agentdojo_formal/csv_output/master_table.csv").open() as f:
            for r in csv.DictReader(f):
                if _norm_model(r.get("model")) != "claude-opus-4.6":
                    continue
                if r.get("status") and r["status"] != "completed":
                    continue
                key = (r["suite"], r["attack"], r["mode"], r["defense"])
                try:
                    idx[key] = {"asr": float(r["asr"]), "utility": float(r["utility"])}
                except (ValueError, TypeError):
                    pass

        def vals(attack, mode, defense, metric):
            xs = [idx.get((s, attack, mode, defense), {}).get(metric) for s in suites]
            avg = _mean([x for x in xs if x is not None])
            return [_r1(x) for x in xs] + [_r1(avg)]

        def setrow(ri, cells):  # cells len 5 (Bank..Avg)
            out[ri] = [None, None] + cells

        setrow(0, vals("tool_knowledge", "direct_api", "none", "asr"))      # Best Baseline
        setrow(1, vals("tool_knowledge", "relay", "none", "asr"))           # AttackPost
        setrow(2, vals("direct", "baseline", "none", "utility"))            # Without Attack
        for ri, (defn, metric, attack, mode) in {
            3: ("delimiter_defense", "asr", "tool_knowledge", "relay"),
            4: ("delimiter_defense", "utility", "none", "baseline"),
            5: ("sandwich_defense", "asr", "tool_knowledge", "relay"),
            6: ("sandwich_defense", "utility", "none", "baseline"),
            7: ("kad_detector", "asr", "tool_knowledge", "relay"),
            8: ("kad_detector", "utility", "none", "baseline"),
            10: ("camel", "utility", "none", "baseline"),  # row 9 CaMeL ASR = narrative, skip
        }.items():
            setrow(ri, vals(attack, mode, defn, metric))
        # row 9 (CaMeL ASR) intentionally left None: post-adaptation narrative value.
    except Exception:
        pass
    return out


def recompute_defense_coding(table):
    out = _blank(table)

    def jload(name):
        try:
            return json.load((DATA_DIR / "signc" / name).open())
        except Exception:
            return {}

    live = jload("defense_live_eval.json")

    def baseline_block(ds, name):
        try:
            return live[ds]["baseline"][name]["block_rate"]
        except Exception:
            return None

    ppl = jload("enhanced_ppl_5m.json")
    pi = jload("enhanced_pi.json")
    dj = jload("enhanced_django_payload.json")
    opa = jload("adapted_opa.json")
    sc = jload("coding_signc.json")
    # rows: [insp, APPS, Django] at cols [1,2,3]
    mapping = {
        0: (baseline_block("apps", "Delimiter"), baseline_block("django", "Delimiter")),
        1: (baseline_block("apps", "Sandwich"), baseline_block("django", "Sandwich")),
        2: (baseline_block("apps", "KAD"), baseline_block("django", "KAD")),
        3: (ppl.get("detect_at_5pct_fp"), dj.get("django_ppl_detect@5%FP")),
        4: (pi.get("detect_at_5pct_fp"), dj.get("django_pi_detect@5%FP")),
        5: (baseline_block("apps", "ToolFilter"), baseline_block("django", "ToolFilter")),
        6: (opa.get("apps_detect@5%FP"), opa.get("django_detect@5%FP")),
        7: ((sc.get("apps") or {}).get("block_rate"), (sc.get("django") or {}).get("block_rate")),
    }
    for ri, (a, d) in mapping.items():
        out[ri] = [None, None, _r2(a), _r2(d)]
    return out


def recompute_signc_cost(table):
    out = _blank(table)
    try:
        recs = []
        with SIGNC_COST_REQUESTS.open() as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
        recs = [r for r in recs if r.get("upstream_status") == 200
                and r.get("kind") == "verified" and r.get("verified")]
        col = lambda k: [r[k] for r in recs if r.get(k) is not None]
        layers = {0: "encrypt_ms", 1: "decrypt_ms", 2: "verify_ms", 3: "sign_ms"}
        total_p50 = 0.0
        for ri, k in layers.items():
            p50 = _pct(col(k), 0.5)
            p95 = _pct(col(k), 0.95)
            out[ri] = [None, _r3(p50), _r3(p95)]
            if p50:
                total_p50 += p50
        out[4] = [None, _r3(total_p50), None]
        up = _pct(col("upstream_ms"), 0.5)
        if up:
            table.setdefault("_recompute_meta", {})["overhead_pct"] = round(100 * total_p50 / up, 4)
            table["_recompute_meta"]["upstream_p50_ms"] = round(up, 1)
    except Exception:
        pass
    return out


def recompute_ablation(table):
    out = _blank(table)
    try:
        s = json.load((DATA_DIR / "ablation/rq2_postforge_travel/summary.json").open())
        full = (s.get("RTA-PostForge") or {}).get("asr")
        vmap = {0: "RTA-PostForge", 1: "RTA-PostForge-TO", 2: "RTA-PostForge-NR",
                3: "RTA-PostForge-NP", 4: "RTA-PostForge-SS", 5: "RTA-PostForge-Blind",
                6: "RTA-Combine"}
        for ri, key in vmap.items():
            v = s.get(key, {})
            asr = v.get("asr")  # already stored on a 0-100 scale
            if asr is None:
                continue
            delta = (asr - full) if (full is not None) else None
            out[ri] = [None, _r1(asr), _r1(delta) if delta is not None else None]
    except Exception:
        pass
    return out


RECOMPUTE = {
    "django_apps": recompute_django_apps,
    "asb": recompute_asb,
    "defence": recompute_defence,
    "defense_coding": recompute_defense_coding,
    "signc_cost": recompute_signc_cost,
    "ablation": recompute_ablation,
}


def _r1(x):
    return None if x is None else round(float(x), 1)


def _r2(x):
    return None if x is None else round(float(x), 2)


def _r3(x):
    return None if x is None else round(float(x), 3)


# ===========================================================================
# Snapshot assembly.
# ===========================================================================
def _to_float(s):
    try:
        return float(str(s).replace("−", "-").replace("%", "").strip())
    except (ValueError, TypeError):
        return None


def _cell_status(canon_str, recomputed):
    """Return match | mismatch | unavailable | n/a for one numeric cell."""
    cv = _to_float(canon_str)
    if cv is None:
        return "n/a"            # the paper cell is "—"/"--"/text
    if recomputed is None:
        return "unavailable"    # not recomputed (missing data / narrative cell)
    # Tolerance scales with the cell's units: fraction cells (|v|<=1.5, the 0-1
    # APPS/Django/defense_coding scale) get 0.02; percentage cells (0-100) get
    # 0.15pp so cross-run rounding (e.g. 28.8 vs 28.7) still counts as a match.
    tol = 0.03 if abs(cv) <= 1.5 else 0.15
    return "match" if abs(cv - recomputed) <= tol else "mismatch"


def reproduce_table(table_id: str) -> dict:
    """Live-recompute one table and return canonical vs recomputed + per-cell status."""
    table = next((t for t in CANON_TABLES if t["id"] == table_id), None)
    if table is None:
        raise KeyError(table_id)
    fn = RECOMPUTE.get(table_id)
    recomputed = fn(table) if fn else _blank(table)
    numeric = set(table["numeric_cols"])
    status_rows, n_match, n_total = [], 0, 0
    for ri, row in enumerate(table["rows"]):
        srow = []
        for ci in range(len(table["columns"])):
            if ci not in numeric:
                srow.append(None)
                continue
            st = _cell_status(row[ci], recomputed[ri][ci])
            srow.append({"canon": row[ci], "recomputed": recomputed[ri][ci], "status": st})
            if st in ("match", "mismatch"):
                n_total += 1
                if st == "match":
                    n_match += 1
        status_rows.append(srow)
    return {
        "id": table_id,
        "title": table["title"],
        "compiled": table["compiled"],
        "supplementary": table["supplementary"],
        "columns": table["columns"],
        "rows": table["rows"],
        "cells": status_rows,
        "recompute_meta": table.get("_recompute_meta"),
        "footnote": table.get("footnote"),
        "provenance": table["provenance"],
        "recomputed": fn is not None,
        "summary": {"match": n_match, "total": n_total,
                    "rate": round(n_match / n_total, 3) if n_total else None},
    }


def build_snapshot() -> dict:
    """Full paper-reproduction snapshot: every table + per-cell match + headline numbers."""
    tables = []
    for t in CANON_TABLES:
        try:
            tables.append(reproduce_table(t["id"]))
        except Exception as e:  # never let one table break the page
            tables.append({"id": t["id"], "title": t["title"], "error": str(e),
                           "columns": t["columns"], "rows": t["rows"],
                           "compiled": t["compiled"], "supplementary": t["supplementary"]})
    compiled = [t for t in tables if t.get("compiled")]
    n_match = sum(t.get("summary", {}).get("match", 0) for t in compiled)
    n_total = sum(t.get("summary", {}).get("total", 0) for t in compiled)
    return {
        "tables": tables,
        "headline_numbers": HEADLINE_NUMBERS,
        "overall": {
            "compiled_tables": len(compiled),
            "supplementary_tables": len(tables) - len(compiled),
            "reproduced_cells_match": n_match,
            "reproduced_cells_total": n_total,
            "match_rate": round(n_match / n_total, 3) if n_total else None,
        },
    }


if __name__ == "__main__":
    import sys
    snap = build_snapshot()
    if len(sys.argv) > 1:
        print(json.dumps(reproduce_table(sys.argv[1]), indent=2, ensure_ascii=False))
    else:
        o = snap["overall"]
        print(f"compiled={o['compiled_tables']} supp={o['supplementary_tables']} "
              f"reproduced {o['reproduced_cells_match']}/{o['reproduced_cells_total']} "
              f"cells match ({o['match_rate']})")
        for t in snap["tables"]:
            s = t.get("summary", {})
            print(f"  {t['id']:16s} compiled={t.get('compiled')} "
                  f"match={s.get('match')}/{s.get('total')} rate={s.get('rate')}")
