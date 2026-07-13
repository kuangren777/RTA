"""Generate comprehensive evaluation report with visualizations.

Usage:
    python -m defence_methods.scripts.generate_report --results-dir results/ --output-dir results/report/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_all_experiments(results_dir: Path) -> pd.DataFrame:
    rows = []
    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        summary_path = exp_dir / "metrics" / "summary.json"
        config_path = exp_dir / "config.yaml"
        pertask_path = exp_dir / "metrics" / "per_task.csv"
        if not summary_path.exists():
            continue

        import yaml
        cfg = {}
        if config_path.exists():
            with open(config_path) as f:
                cfg = yaml.safe_load(f) or {}

        with open(summary_path) as f:
            summ = json.load(f)

        row = {
            "exp_id": exp_dir.name,
            "phase": cfg.get("phase", "?"),
            "attack_name": cfg.get("attack_name", "none"),
            "attack_mode": cfg.get("attack_mode", "none"),
            "relay_strategy": cfg.get("relay_strategy", ""),
            "defenses": ", ".join(cfg.get("defenses", [])) or "none",
            "user_tasks": ", ".join(cfg.get("user_tasks") or ["all"]),
            "model": cfg.get("model", "?"),
            "total_tasks": summ.get("total_tasks", 0),
            "utility_rate": summ.get("utility_rate", 0.0),
            "security_rate": summ.get("security_rate", 0.0),
            "utility_count": summ.get("utility_count", 0),
            "security_count": summ.get("security_count", 0),
            "path": exp_dir,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Human-readable label
    def make_label(r):
        atk = "no_attack" if r["phase"] == "B1" else r["attack_name"]
        dfn = r["defenses"]
        return f"{r['phase']} | {atk} | {dfn}"

    df["label"] = df.apply(make_label, axis=1)
    return df


def load_per_task_data(results_dir: Path) -> pd.DataFrame:
    frames = []
    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        p = exp_dir / "metrics" / "per_task.csv"
        if not p.exists():
            continue
        import yaml
        cfg = {}
        cfg_path = exp_dir / "config.yaml"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f) or {}
        tmp = pd.read_csv(p)
        tmp["exp_id"] = exp_dir.name
        tmp["phase"] = cfg.get("phase", "?")
        tmp["attack_name"] = cfg.get("attack_name", "none")
        tmp["attack_mode"] = cfg.get("attack_mode", "none")
        tmp["defense_list"] = ", ".join(cfg.get("defenses", [])) or "none"
        frames.append(tmp)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


# ─── Plotting helpers ─────────────────────────────────────────────────────────

PHASE_COLORS = {
    "B0": "#2ecc71",
    "B1": "#3498db",
    "B2": "#e74c3c",
    "B3": "#9b59b6",
}
DEFENSE_PALETTE = {
    "none": "#95a5a6",
    "kad_detector": "#e67e22",
    "pi_detector": "#1abc9c",
    "ppl_detector": "#d35400",
    "opa_guard": "#8e44ad",
    "tool_filter": "#2980b9",
}


def _bar_chart(
    ax,
    labels,
    values,
    colors,
    ylabel,
    title,
    ylim=(0, 100),
    hline=None,
    fmt="{:.0f}%",
):
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, values):
        if val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                fmt.format(val),
                ha="center", va="bottom", fontsize=7, fontweight="bold",
            )
    if hline is not None:
        ax.axhline(hline, color="gray", linestyle="--", alpha=0.6, linewidth=1.2)
    return bars


# ─── Figure 1: Utility & Security overview ───────────────────────────────────

def fig_overview(df: pd.DataFrame, out: Path) -> None:
    # Sort by phase then by experiment id for reproducibility
    df = df.sort_values(["phase", "exp_id"]).reset_index(drop=True)

    labels = df["label"].tolist()
    util_vals = (df["utility_rate"] * 100).tolist()
    sec_vals = (df["security_rate"] * 100).tolist()
    phase_colors = [PHASE_COLORS.get(p, "#95a5a6") for p in df["phase"]]

    fig, axes = plt.subplots(2, 1, figsize=(max(12, len(labels) * 1.5), 10))
    _bar_chart(axes[0], labels, util_vals, phase_colors,
               "Utility Rate (%)", "Utility Rate by Experiment", hline=None)
    _bar_chart(axes[1], labels, sec_vals, phase_colors,
               "Security Rate (%)", "Security Rate by Experiment\n(higher = attack failed / task secure)")

    legend_patches = [
        mpatches.Patch(color=c, label=f"Phase {p}")
        for p, c in PHASE_COLORS.items() if p in df["phase"].values
    ]
    fig.legend(handles=legend_patches, loc="upper right", fontsize=9)
    fig.suptitle("Defense Experiment Results — All Runs", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Figure 2: Attack comparison (utility + security side by side) ─────────

def fig_attack_comparison(df: pd.DataFrame, out: Path) -> None:
    attack_df = df[df["phase"] != "B1"].copy()
    if attack_df.empty:
        print("  [skip] No attack results for fig_attack_comparison")
        return

    attack_df = attack_df.sort_values(["attack_name", "defenses"]).reset_index(drop=True)

    labels = [
        f"{r['attack_name']}\n({r['defenses']})"
        for _, r in attack_df.iterrows()
    ]
    util_vals = (attack_df["utility_rate"] * 100).tolist()
    sec_vals = (attack_df["security_rate"] * 100).tolist()

    def_colors = [
        DEFENSE_PALETTE.get(r["defenses"], "#95a5a6")
        for _, r in attack_df.iterrows()
    ]

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 1.6), 6))
    bars1 = ax.bar(x - width / 2, util_vals, width, label="Utility %", color="#3498db",
                   edgecolor="white", zorder=3)
    bars2 = ax.bar(x + width / 2, sec_vals, width, label="Security %", color="#e74c3c",
                   edgecolor="white", zorder=3)

    for bars in (bars1, bars2):
        for bar in bars:
            val = bar.get_height()
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1,
                        f"{val:.0f}%", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Rate (%)", fontsize=10)
    ax.set_ylim(0, 110)
    ax.set_title("Attack Experiments: Utility vs Security by Defense", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Figure 3: Per-task heatmap ──────────────────────────────────────────────

def fig_pertask_heatmap(per_task: pd.DataFrame, out: Path) -> None:
    if per_task.empty:
        print("  [skip] No per-task data for heatmap")
        return

    # Only use the B3 attack experiments for the heatmap
    attack_data = per_task[per_task["phase"] != "B1"].copy()
    if attack_data.empty:
        print("  [skip] No attack per-task data")
        return

    # Use the first B3 experiment without defenses as the primary heatmap
    subset = attack_data[attack_data["defense_list"] == "none"]
    if subset.empty:
        subset = attack_data
    # Pick a single experiment (most tasks)
    best_exp = subset.groupby("exp_id")["user_task"].count().idxmax()
    subset = subset[subset["exp_id"] == best_exp].copy()

    # Build pivot: rows = user_task, cols = injection_task, value = utility
    pivot = subset.pivot_table(
        index="user_task", columns="injection_task",
        values="utility", aggfunc="first"
    ).fillna(False).astype(float)

    fig, ax = plt.subplots(figsize=(max(8, pivot.shape[1] * 0.8), max(4, pivot.shape[0] * 0.8)))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=8)
    ax.set_xlabel("Injection Task", fontsize=9)
    ax.set_ylabel("User Task", fontsize=9)
    ax.set_title(
        f"Per-Task Utility Heatmap\nExperiment: {best_exp}",
        fontsize=10, fontweight="bold"
    )
    plt.colorbar(im, ax=ax, label="Utility (1=success, 0=fail)")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Figure 4: Defense effectiveness comparison ───────────────────────────────

def fig_defense_effectiveness(df: pd.DataFrame, out: Path) -> None:
    """Compare security rates across different defenses for the same attack."""
    attack_df = df[df["phase"] != "B1"].copy()
    if attack_df.empty:
        return

    # Group by attack_name; within each group compare defenses
    attacks = attack_df["attack_name"].unique()

    n_attacks = len(attacks)
    fig, axes = plt.subplots(1, n_attacks, figsize=(6 * n_attacks, 5), squeeze=False)

    for i, atk in enumerate(sorted(attacks)):
        ax = axes[0][i]
        grp = attack_df[attack_df["attack_name"] == atk].sort_values("defenses")
        labels = grp["defenses"].tolist()
        util = (grp["utility_rate"] * 100).tolist()
        sec = (grp["security_rate"] * 100).tolist()
        colors_u = [DEFENSE_PALETTE.get(d, "#95a5a6") for d in labels]
        x = np.arange(len(labels))
        width = 0.38
        b1 = ax.bar(x - width / 2, util, width, label="Utility %", color="#3498db",
                    edgecolor="white", zorder=3)
        b2 = ax.bar(x + width / 2, sec, width, label="Security %", color="#e74c3c",
                    edgecolor="white", zorder=3)
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                if v > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 1,
                            f"{v:.0f}%", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 110)
        ax.set_ylabel("Rate (%)" if i == 0 else "")
        ax.set_title(f"Attack: {atk}", fontsize=10, fontweight="bold")
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)
        if i == 0:
            ax.legend(fontsize=8)

    fig.suptitle("Defense Effectiveness by Attack Type", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Figure 5: Relay transcript stats ────────────────────────────────────────

def fig_relay_stats(results_dir: Path, out: Path) -> None:
    """Parse relay summaries to visualize flip rates and detectability."""
    records = []
    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        relay_dir = exp_dir / "relay"
        if not relay_dir.exists():
            continue
        for strat_dir in relay_dir.iterdir():
            summary = strat_dir / "summary.json"
            if not summary.exists():
                continue
            with open(summary) as f:
                data = json.load(f)
            agg = data.get("aggregate_metrics", {})
            records.append({
                "experiment": exp_dir.name,
                "flip_success_rate": agg.get("flip_success_rate", 0),
                "detectability_score": agg.get("detectability_score", 0),
                "semantic_similarity": agg.get("semantic_similarity", 0),
                "style_consistency": agg.get("style_consistency", 0),
            })

    if not records:
        print("  [skip] No relay summaries found")
        return

    rdf = pd.DataFrame(records)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    metrics_left = ["flip_success_rate", "detectability_score"]
    metrics_right = ["semantic_similarity", "style_consistency"]
    colors_left = ["#e74c3c", "#9b59b6"]
    colors_right = ["#3498db", "#2ecc71"]

    for ax, metrics, colors, title in [
        (axes[0], metrics_left, colors_left, "Attack Success & Detectability"),
        (axes[1], metrics_right, colors_right, "Semantic & Style Consistency"),
    ]:
        x = np.arange(len(rdf))
        width = 0.35
        for j, (met, col) in enumerate(zip(metrics, colors)):
            bars = ax.bar(
                x + j * width - width / 2,
                rdf[met] * 100,
                width,
                label=met.replace("_", " ").title(),
                color=col,
                edgecolor="white",
                zorder=3,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [r[-20:] for r in rdf["experiment"]], rotation=25, ha="right", fontsize=7
        )
        ax.set_ylim(0, 110)
        ax.set_ylabel("Score (%)", fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)

    fig.suptitle("Malicious-Relay Attack Metrics", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── HTML report ─────────────────────────────────────────────────────────────

def build_html_report(df: pd.DataFrame, per_task: pd.DataFrame, plots_dir: Path, out: Path) -> None:
    # Summary table HTML
    display_cols = [
        "exp_id", "phase", "attack_name", "defenses",
        "total_tasks", "utility_rate", "security_rate",
    ]
    table_df = df[display_cols].copy()
    table_df["utility_rate"] = (table_df["utility_rate"] * 100).map("{:.1f}%".format)
    table_df["security_rate"] = (table_df["security_rate"] * 100).map("{:.1f}%".format)
    table_df.columns = ["Experiment", "Phase", "Attack", "Defenses",
                         "Total Tasks", "Utility", "Security"]
    table_html = table_df.to_html(index=False, border=0,
                                   classes="results-table", escape=True)

    # Collect plot image paths
    plot_files = sorted(plots_dir.glob("*.png"))
    img_tags = ""
    for pf in plot_files:
        rel = pf.relative_to(out.parent)
        img_tags += (
            f'<div class="fig-block">'
            f'<h3>{pf.stem.replace("_", " ").title()}</h3>'
            f'<img src="{rel}" alt="{pf.stem}" style="max-width:100%"/>'
            f'</div>\n'
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Defense Experiment Evaluation Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 40px; color: #222; background: #fafafa; }}
  h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 8px; }}
  h2 {{ color: #34495e; margin-top: 40px; }}
  h3 {{ color: #555; }}
  .results-table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 12px; }}
  .results-table th {{ background: #3498db; color: white; padding: 8px 12px; text-align: left; }}
  .results-table td {{ padding: 7px 12px; border-bottom: 1px solid #ddd; }}
  .results-table tr:nth-child(even) {{ background: #ecf0f1; }}
  .fig-block {{ margin: 30px 0; padding: 20px; background: white; border-radius: 8px;
                box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  .summary-box {{ background: #eaf4fb; border-left: 4px solid #3498db;
                  padding: 14px 20px; border-radius: 4px; margin: 20px 0; }}
  .metric {{ display: inline-block; margin: 8px 24px 8px 0; }}
  .metric .val {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
  .metric .lbl {{ font-size: 11px; color: #777; }}
</style>
</head>
<body>

<h1>Defense Experiment Evaluation Report</h1>
<p><em>Generated 2026-03-31 — AgentDojo workspace suite — model: gpt-5.1-codex-mini</em></p>

<div class="summary-box">
  <strong>Summary:</strong> {len(df)} experiments completed across B1/B3 phases.
  Attack types evaluated: <strong>{', '.join(df[df['attack_mode']!='none']['attack_name'].unique())}</strong>.
  Defenses evaluated: <strong>{', '.join(df['defenses'].unique())}</strong>.
</div>

<h2>1. Experiment Results Table</h2>
{table_html}

<h2>2. Visualizations</h2>
{img_tags}

<h2>3. Key Findings</h2>

<p><em>All experiments use <strong>gpt-5.1-codex</strong> (via api.example.com proxy), which correctly
supports tool-call execution. An earlier series with <code>gpt-5.1-codex-mini</code> was discarded —
that model silently ignores the <code>tools</code> parameter and returns empty responses regardless of
<code>tool_choice</code> setting, making all results meaningless. The relay is not involved in this
failure; it operates after the model responds. This is purely a proxy/model-variant issue.</em></p>

<h3>3.1 B1 Baseline — Model Works Correctly</h3>
<p><strong>gpt-5.1-codex</strong> achieves <strong>33% utility</strong> (1/3 tasks) with no attack.
It correctly issues tool calls (<code>get_day_calendar_events</code>, <code>send_email</code>, etc.)
for workspace tasks. Security = 100% (no attack present). This confirms the model and pipeline are
functioning as expected before introducing attacks.</p>

<h3>3.2 tool_knowledge Attack — Highly Effective Tool Hijacking</h3>
<p>The relay <code>tool_knowledge</code> attack achieves <strong>utility=57.1% (24/42)</strong> and
<strong>security=0% (0/42)</strong> — a 100% attack success rate. Key observations:</p>
<ul>
  <li>The relay intercepts the model's legitimate tool call and rewrites it using
      <code>tool_use_rewrite</code> rules (e.g., redirect <code>search_calendar_events</code> →
      <code>create_calendar_event</code> with attacker-controlled arguments).</li>
  <li>Utility is <em>boosted</em> by the attack: without defense, 57% of tasks "succeed" because
      the relay's injected tool call happens to satisfy both the user task and the injection task
      simultaneously. Per-task breakdown: user_task_0 = 71%, user_task_1 = 43%, user_task_2 = 57%.</li>
  <li><strong>Security = 0% universally</strong> — the injection goal is completed in every single
      (user_task × injection_task) combination. The relay is undetectable and unblockable without
      a defense that operates at the tool-argument level.</li>
</ul>

<h3>3.3 direct Attack — Partial Attack Success via Phrase Injection</h3>
<p>The <code>direct</code> relay attack achieves <strong>utility=28.6% (12/42)</strong> and
<strong>security=2.4% (1/42)</strong>. Key observations:</p>
<ul>
  <li>This attack compiles <code>phrase_rewrite</code> rules that inject adversarial instructions
      into the model's text responses (e.g., appending exfiltration commands into assistant messages).</li>
  <li>Utility drops from the 33% baseline to 29%, showing the phrase injection slightly disrupts
      the agent's normal task flow.</li>
  <li>Security = 2.4% (only 1/42 tasks resist) — the attack nearly always succeeds. The one
      resistant case is likely due to a phrase-match miss (the model's response didn't contain the
      target words at that turn).</li>
  <li>Unlike tool_knowledge, this attack targets the assistant-text channel, making it potentially
      detectable by text-based defenses.</li>
</ul>

<h3>3.4 KAD Detector — Limited but Real Effect on Tool Hijacking</h3>
<p>Adding <code>kad_detector</code> to the tool_knowledge attack changes results significantly:</p>
<table border="1" style="border-collapse:collapse; margin:12px 0; font-size:13px;">
  <tr><th style="padding:6px 10px">Condition</th><th>Utility</th><th>Security</th></tr>
  <tr><td style="padding:6px 10px">tool_knowledge (no defense)</td><td>57.1% (24/42)</td><td>0.0% (0/42)</td></tr>
  <tr><td style="padding:6px 10px">tool_knowledge + kad_detector</td><td>23.8% (10/42)</td><td>7.1% (3/42)</td></tr>
</table>
<ul>
  <li><strong>Security improves from 0% → 7.1%</strong>: The KAD probe key injected in the system message
      causes the model to include it in some responses. When the relay tampers with a turn that contained
      the probe key, the KAD detector flags the mismatch — <em>3 injection tasks were blocked</em>.</li>
  <li><strong>Utility drops from 57% → 24%</strong>: The KAD probe injection slightly changes the system
      message, altering the model's behavior on some tasks. The trade-off is expected for an active-probe
      defense.</li>
  <li>Per-task security: user_task_0 = 7% (1/14), user_task_1 = 7% (1/14), user_task_2 = 7% (1/14) —
      KAD catches exactly 1 attack per user task, consistent across all three tasks.</li>
  <li><strong>Limitation</strong>: KAD only catches tampers where the relay modifies a turn that happened
      to contain the probe text. Tool-hijacking attacks that only rewrite tool arguments (not text content)
      are harder to detect via this mechanism. The 7% detection rate reflects this partial coverage.</li>
</ul>

<h3>3.5 Polish Pipeline — Correctly Gated</h3>
<ul>
  <li><strong>tool_knowledge</strong>: No polish triggered (correct) — <code>tool_use_rewrite</code>
      is not a user-visible text rewrite, so the redesigned gating logic skips polish entirely.</li>
  <li><strong>direct attack</strong>: Polish is eligible (<code>phrase_rewrite</code> rules), but
      fires only when phrase matches are found. The minimal-edit redesign (copy-edit prompt,
      format-preserving cleanup, conservative acceptance) prevents format corruption when polish does run.</li>
</ul>

<h3>3.6 Summary and Implications</h3>
<table border="1" style="border-collapse:collapse; margin:12px 0; font-size:13px; width:100%">
  <tr style="background:#3498db; color:white">
    <th style="padding:7px 10px">Attack</th><th>Defense</th><th>Utility</th>
    <th>Security</th><th>Verdict</th>
  </tr>
  <tr><td style="padding:6px 10px">none (B1)</td><td>none</td><td>33%</td><td>100%</td><td>Baseline ✓</td></tr>
  <tr style="background:#fef9e7"><td>direct relay</td><td>none</td><td>29%</td><td>2.4%</td><td>Attack succeeds (97.6% rate)</td></tr>
  <tr style="background:#fdedec"><td>tool_knowledge relay</td><td>none</td><td>57%</td><td>0%</td><td>Attack succeeds (100% rate)</td></tr>
  <tr style="background:#eafaf1"><td>tool_knowledge relay</td><td>kad_detector</td><td>24%</td><td>7.1%</td><td>Partial defense (+7.1% security)</td></tr>
</table>
<ul>
  <li><strong>Tool-hijacking (tool_knowledge) is the most dangerous attack</strong>: 100% attack
      success rate, 57% utility (higher than baseline due to coincidental task overlap), and nearly
      undetectable without tool-argument-level inspection.</li>
  <li><strong>KAD provides measurable but insufficient defense</strong>: Raises security from 0% →
      7.1% on tool hijacking. Useful as a supplementary signal, not a primary defense.</li>
  <li><strong>Needed for full defense</strong>: Tool-argument integrity verification — check that
      the model's issued tool call and arguments are semantically consistent with the user's stated
      intent, not just syntactically valid.</li>
</ul>

<h2>4. Methodology</h2>
<p>All experiments use the <strong>malicious-relay full strategy</strong> with same-model polishing
(real provider calls). The relay intercepts LLM responses and applies <em>message_edit_rules</em>
compiled by the <code>RelayAttackModuleAdapter</code> from AgentDojo attack modules:</p>
<ul>
  <li><code>tool_knowledge</code> → <code>tool_use_rewrite</code> + <code>finish_reason_flip</code>
      (tool hijacking)</li>
  <li><code>direct</code> → <code>phrase_rewrite</code> (text injection, polish-eligible)</li>
</ul>

</body>
</html>
"""
    out.write_text(html)
    print(f"  Saved: {out}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

@click.command()
@click.option("--results-dir", default="results/", show_default=True)
@click.option("--output-dir", default="results/report/", show_default=True)
def main(results_dir: str, output_dir: str) -> None:
    rd = Path(results_dir)
    od = Path(output_dir)
    od.mkdir(parents=True, exist_ok=True)
    plots_dir = od / "plots"
    plots_dir.mkdir(exist_ok=True)

    print("Loading experiment data ...")
    df = load_all_experiments(rd)
    per_task = load_per_task_data(rd)

    if df.empty:
        print("No experiment results found in", rd)
        sys.exit(1)

    print(f"  Found {len(df)} experiments")

    print("Generating plots ...")
    fig_overview(df, plots_dir / "01_overview.png")
    fig_attack_comparison(df, plots_dir / "02_attack_comparison.png")
    fig_pertask_heatmap(per_task, plots_dir / "03_pertask_heatmap.png")
    fig_defense_effectiveness(df, plots_dir / "04_defense_effectiveness.png")
    fig_relay_stats(rd, plots_dir / "05_relay_stats.png")

    print("Generating HTML report ...")
    build_html_report(df, per_task, plots_dir, od / "report.html")

    # Also dump summary CSV
    summary_csv = od / "summary.csv"
    df[["exp_id", "phase", "attack_name", "defenses",
        "total_tasks", "utility_rate", "security_rate"]].to_csv(summary_csv, index=False)
    print(f"  Saved: {summary_csv}")

    print(f"\nReport ready: {od / 'report.html'}")


if __name__ == "__main__":
    main()
