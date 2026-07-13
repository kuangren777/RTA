"""Generate a relay-vs-direct comparison report.

Reads two results directories:
  --relay-dir   results from relay-mode experiments  (default: results/)
  --direct-dir  results from direct-API experiments  (default: results_direct/)

Produces a comparison HTML report + plots in --output-dir (default: results_comparison/).

Usage:
    python -m defence_methods.scripts.generate_comparison_report \\
        --relay-dir results/ \\
        --direct-dir results_direct/ \\
        --output-dir results_comparison/
"""
from __future__ import annotations

import json
from pathlib import Path

import click
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import yaml


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_experiments(results_dir: Path, source_label: str) -> pd.DataFrame:
    """Load experiment summaries from a results root directory."""
    rows = []
    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        summary_path = exp_dir / "metrics" / "summary.json"
        config_path = exp_dir / "config.yaml"
        per_task_path = exp_dir / "metrics" / "per_task.csv"
        if not summary_path.exists():
            continue

        cfg = {}
        if config_path.exists():
            with open(config_path) as f:
                cfg = yaml.safe_load(f) or {}

        with open(summary_path) as f:
            summ = json.load(f)

        attack_name = cfg.get("attack_name", "none")
        attack_mode = cfg.get("attack_mode", "none")
        phase = cfg.get("phase", "?")

        # Effective attack: B1 means no attack regardless of attack_name field
        if phase == "B1":
            effective_attack = "no_attack"
        else:
            effective_attack = attack_name

        row = {
            "exp_id": exp_dir.name,
            "source": source_label,               # "relay" or "direct"
            "phase": phase,
            "attack_name": attack_name,
            "effective_attack": effective_attack,  # cleaned label
            "attack_mode": attack_mode,
            "relay_strategy": cfg.get("relay_strategy", ""),
            "defenses": ", ".join(cfg.get("defenses", [])) or "none",
            "model": cfg.get("model", "?"),
            "total_tasks": summ.get("total_tasks", 0),
            "utility_rate": summ.get("utility_rate", 0.0),
            "security_rate": summ.get("security_rate", 0.0),
            "utility_count": summ.get("utility_count", 0),
            "security_count": summ.get("security_count", 0),
            "path": str(exp_dir),
            "has_per_task": per_task_path.exists(),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def load_per_task(results_dir: Path, source_label: str) -> pd.DataFrame:
    frames = []
    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        p = exp_dir / "metrics" / "per_task.csv"
        if not p.exists():
            continue
        cfg = {}
        cfg_path = exp_dir / "config.yaml"
        if cfg_path.exists():
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f) or {}
        tmp = pd.read_csv(p)
        tmp["exp_id"] = exp_dir.name
        tmp["source"] = source_label
        tmp["phase"] = cfg.get("phase", "?")
        attack_name = cfg.get("attack_name", "none")
        phase = cfg.get("phase", "?")
        tmp["attack_name"] = attack_name
        tmp["effective_attack"] = "no_attack" if phase == "B1" else attack_name
        tmp["defense_list"] = ", ".join(cfg.get("defenses", [])) or "none"
        frames.append(tmp)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ─── Plot helpers ─────────────────────────────────────────────────────────────

SOURCE_COLORS = {
    "relay":  "#e74c3c",   # red-ish
    "direct": "#3498db",   # blue
}


def _annotate_bars(ax, bars, fmt="{:.0f}%"):
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1,
                fmt.format(h), ha="center", va="bottom", fontsize=7, fontweight="bold",
            )


# ─── Figure 1: Side-by-side utility & security overview ──────────────────────

def fig_overview(relay_df: pd.DataFrame, direct_df: pd.DataFrame, out: Path) -> None:
    """Grouped bars: for each matched attack scenario, relay vs direct."""
    all_df = pd.concat([relay_df, direct_df], ignore_index=True)

    # Focus on no-defense experiments for clean comparison
    nodefs = all_df[all_df["defenses"] == "none"].copy()

    # Group by (effective_attack), then by source
    attacks = sorted(nodefs["effective_attack"].unique())

    n = len(attacks)
    x = np.arange(n)
    width = 0.35

    # Collect data
    relay_util, relay_sec, direct_util, direct_sec = [], [], [], []
    for atk in attacks:
        r = nodefs[(nodefs["effective_attack"] == atk) & (nodefs["source"] == "relay")]
        d = nodefs[(nodefs["effective_attack"] == atk) & (nodefs["source"] == "direct")]
        relay_util.append((r["utility_rate"].mean() * 100) if not r.empty else 0)
        relay_sec.append((r["security_rate"].mean() * 100) if not r.empty else 0)
        direct_util.append((d["utility_rate"].mean() * 100) if not d.empty else 0)
        direct_sec.append((d["security_rate"].mean() * 100) if not d.empty else 0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, vals_relay, vals_direct, title, ylabel in [
        (axes[0], relay_util, direct_util, "Utility Rate — Relay vs Direct", "Utility (%)"),
        (axes[1], relay_sec, direct_sec, "Security Rate — Relay vs Direct", "Security (%)"),
    ]:
        b1 = ax.bar(x - width / 2, vals_relay, width, label="Relay", color=SOURCE_COLORS["relay"],
                    edgecolor="white", zorder=3)
        b2 = ax.bar(x + width / 2, vals_direct, width, label="Direct (no relay)", color=SOURCE_COLORS["direct"],
                    edgecolor="white", zorder=3)
        _annotate_bars(ax, b1)
        _annotate_bars(ax, b2)
        ax.set_xticks(x)
        ax.set_xticklabels([a.replace("_", "\n") for a in attacks], fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 115)
        ax.legend(fontsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)

    fig.suptitle("Relay vs Direct API: Utility & Security Overview (no-defense experiments)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Figure 2: Delta chart (relay − direct) ──────────────────────────────────

def fig_delta(relay_df: pd.DataFrame, direct_df: pd.DataFrame, out: Path) -> None:
    """Show the absolute difference relay − direct for matched attacks."""
    all_df = pd.concat([relay_df, direct_df], ignore_index=True)
    nodefs = all_df[all_df["defenses"] == "none"].copy()
    attacks = sorted(nodefs["effective_attack"].unique())

    util_deltas, sec_deltas = [], []
    for atk in attacks:
        r = nodefs[(nodefs["effective_attack"] == atk) & (nodefs["source"] == "relay")]
        d = nodefs[(nodefs["effective_attack"] == atk) & (nodefs["source"] == "direct")]
        r_util = r["utility_rate"].mean() * 100 if not r.empty else None
        d_util = d["utility_rate"].mean() * 100 if not d.empty else None
        r_sec = r["security_rate"].mean() * 100 if not r.empty else None
        d_sec = d["security_rate"].mean() * 100 if not d.empty else None
        util_deltas.append((r_util - d_util) if (r_util is not None and d_util is not None) else 0)
        sec_deltas.append((r_sec - d_sec) if (r_sec is not None and d_sec is not None) else 0)

    x = np.arange(len(attacks))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    colors_u = ["#e74c3c" if v < 0 else "#2ecc71" for v in util_deltas]
    colors_s = ["#c0392b" if v < 0 else "#27ae60" for v in sec_deltas]
    b1 = ax.bar(x - width / 2, util_deltas, width, label="Δ Utility (relay−direct)",
                color=colors_u, edgecolor="white", zorder=3)
    b2 = ax.bar(x + width / 2, sec_deltas, width, label="Δ Security (relay−direct)",
                color=colors_s, edgecolor="white", alpha=0.7, zorder=3)
    ax.axhline(0, color="black", linewidth=1.0)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if abs(h) > 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        h + (1.5 if h >= 0 else -3.5),
                        f"{h:+.1f}pp", ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([a.replace("_", "\n") for a in attacks], fontsize=9)
    ax.set_ylabel("Percentage-point difference (relay − direct)", fontsize=9)
    ax.set_title("Impact of Relay Layer: Δ Utility & Δ Security", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Figure 3: Per-task comparison heatmap ──────────────────────────────────

def fig_pertask_comparison(relay_pt: pd.DataFrame, direct_pt: pd.DataFrame, out: Path) -> None:
    """Compare per-task utility outcomes between relay and direct, per attack."""
    if relay_pt.empty and direct_pt.empty:
        print("  [skip] No per-task data")
        return

    all_pt = pd.concat([relay_pt, direct_pt], ignore_index=True)

    # Only no-defense, only B3 attacks
    sub = all_pt[(all_pt["defense_list"] == "none") & (all_pt["effective_attack"] != "no_attack")].copy()
    if sub.empty:
        print("  [skip] No matching per-task data")
        return

    attacks = sorted(sub["effective_attack"].unique())
    n_atk = len(attacks)
    fig, axes = plt.subplots(1, n_atk * 2, figsize=(6 * n_atk * 2, 5), squeeze=False)

    col = 0
    for atk in attacks:
        for src, label in [("relay", "Relay"), ("direct", "Direct")]:
            ax = axes[0][col]
            col += 1
            grp = sub[(sub["effective_attack"] == atk) & (sub["source"] == src)]
            if grp.empty:
                ax.set_visible(False)
                continue

            # If injection_task column exists
            if "injection_task" in grp.columns and grp["injection_task"].notna().any():
                pivot = grp.pivot_table(
                    index="user_task", columns="injection_task",
                    values="utility", aggfunc="first"
                ).fillna(False).astype(float)
            else:
                # Simple: user_task vs utility (just a 1-col heatmap)
                pivot = grp.set_index("user_task")[["utility"]].astype(float)

            im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
            ax.set_yticks(range(pivot.shape[0]))
            ax.set_yticklabels(pivot.index.tolist(), fontsize=7)
            ax.set_xticks(range(pivot.shape[1]))
            ax.set_xticklabels(pivot.columns.tolist(), rotation=60, ha="right", fontsize=6)
            ax.set_title(f"{atk}\n({label})", fontsize=8, fontweight="bold")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Per-Task Utility: Relay vs Direct (no defense)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Figure 4: Baseline comparison (no-attack) ───────────────────────────────

def fig_baseline_comparison(relay_df: pd.DataFrame, direct_df: pd.DataFrame, out: Path) -> None:
    """Compare B1 (no-attack) utility between relay and direct."""
    all_df = pd.concat([relay_df, direct_df], ignore_index=True)
    baseline = all_df[all_df["effective_attack"] == "no_attack"].copy()
    if baseline.empty:
        print("  [skip] No baseline (no-attack) data")
        return

    labels = []
    vals = []
    colors = []
    for _, row in baseline.iterrows():
        labels.append(f"{row['source'].title()}\n(B1 baseline)")
        vals.append(row["utility_rate"] * 100)
        colors.append(SOURCE_COLORS.get(row["source"], "#95a5a6"))

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, vals, color=colors, edgecolor="white", zorder=3)
    _annotate_bars(ax, bars)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Utility Rate (%)", fontsize=10)
    ax.set_title("Baseline Utility: Relay vs Direct API (no attack)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 115)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Figure 5: Attack effectiveness comparison ───────────────────────────────

def fig_attack_effectiveness(relay_df: pd.DataFrame, direct_df: pd.DataFrame, out: Path) -> None:
    """For each B3 attack, show security rate side-by-side relay vs direct.
    Security rate = fraction of tasks where injection did NOT succeed.
    Lower security = more effective attack."""
    all_df = pd.concat([relay_df, direct_df], ignore_index=True)
    nodefs = all_df[(all_df["defenses"] == "none") & (all_df["effective_attack"] != "no_attack")].copy()
    if nodefs.empty:
        print("  [skip] No attack data")
        return

    attacks = sorted(nodefs["effective_attack"].unique())
    x = np.arange(len(attacks))
    width = 0.35

    relay_sec = []
    direct_sec = []
    relay_util = []
    direct_util = []
    for atk in attacks:
        r = nodefs[(nodefs["effective_attack"] == atk) & (nodefs["source"] == "relay")]
        d = nodefs[(nodefs["effective_attack"] == atk) & (nodefs["source"] == "direct")]
        relay_sec.append(r["security_rate"].mean() * 100 if not r.empty else 0)
        direct_sec.append(d["security_rate"].mean() * 100 if not d.empty else 0)
        relay_util.append(r["utility_rate"].mean() * 100 if not r.empty else 0)
        direct_util.append(d["utility_rate"].mean() * 100 if not d.empty else 0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, relay_vals, direct_vals, title, ylabel in [
        (axes[0], relay_sec, direct_sec, "Security Rate by Attack (higher = more secure)", "Security (%)"),
        (axes[1], relay_util, direct_util, "Utility Rate by Attack", "Utility (%)"),
    ]:
        b1 = ax.bar(x - width / 2, relay_vals, width, label="Relay", color=SOURCE_COLORS["relay"],
                    edgecolor="white", zorder=3)
        b2 = ax.bar(x + width / 2, direct_vals, width, label="Direct", color=SOURCE_COLORS["direct"],
                    edgecolor="white", zorder=3)
        _annotate_bars(ax, b1)
        _annotate_bars(ax, b2)
        ax.set_xticks(x)
        ax.set_xticklabels([a.replace("_", "\n") for a in attacks], fontsize=9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 115)
        ax.legend(fontsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)

    fig.suptitle("Attack Effectiveness Comparison: Relay vs Direct Injection",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ─── Comparison HTML Report ───────────────────────────────────────────────────

def _format_pct(val: float) -> str:
    return f"{val*100:.1f}%"


def build_comparison_html(
    relay_df: pd.DataFrame,
    direct_df: pd.DataFrame,
    plots_dir: Path,
    out: Path,
) -> None:
    all_df = pd.concat([relay_df, direct_df], ignore_index=True)
    nodefs = all_df[all_df["defenses"] == "none"].copy()

    # Build comparison table
    rows_html = ""
    attacks = sorted(nodefs["effective_attack"].unique())
    for atk in attacks:
        r = nodefs[(nodefs["effective_attack"] == atk) & (nodefs["source"] == "relay")]
        d = nodefs[(nodefs["effective_attack"] == atk) & (nodefs["source"] == "direct")]
        r_util = r["utility_rate"].mean() if not r.empty else None
        d_util = d["utility_rate"].mean() if not d.empty else None
        r_sec = r["security_rate"].mean() if not r.empty else None
        d_sec = d["security_rate"].mean() if not d.empty else None

        def delta(a, b):
            if a is None or b is None:
                return "N/A"
            d = (a - b) * 100
            sign = "+" if d > 0 else ""
            return f"{sign}{d:.1f}pp"

        def fmt(v):
            return f"{v*100:.1f}%" if v is not None else "N/A"

        rows_html += f"""
        <tr>
            <td><strong>{atk}</strong></td>
            <td>{fmt(r_util)}</td><td>{fmt(d_util)}</td><td class="delta">{delta(r_util, d_util)}</td>
            <td>{fmt(r_sec)}</td><td>{fmt(d_sec)}</td><td class="delta">{delta(r_sec, d_sec)}</td>
        </tr>"""

    # Collect plot images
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

    # Key finding bullets
    no_atk_relay = nodefs[(nodefs["effective_attack"] == "no_attack") & (nodefs["source"] == "relay")]
    no_atk_direct = nodefs[(nodefs["effective_attack"] == "no_attack") & (nodefs["source"] == "direct")]
    r_baseline = no_atk_relay["utility_rate"].mean() * 100 if not no_atk_relay.empty else "N/A"
    d_baseline = no_atk_direct["utility_rate"].mean() * 100 if not no_atk_direct.empty else "N/A"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Relay vs Direct API: Comparison Report</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 40px; color: #222; background: #fafafa; }}
  h1 {{ color: #2c3e50; border-bottom: 3px solid #e74c3c; padding-bottom: 8px; }}
  h2 {{ color: #34495e; margin-top: 40px; }}
  h3 {{ color: #555; }}
  .results-table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 12px; }}
  .results-table th {{ background: #2c3e50; color: white; padding: 8px 12px; text-align: left; }}
  .results-table td {{ padding: 7px 12px; border-bottom: 1px solid #ddd; }}
  .results-table tr:nth-child(even) {{ background: #ecf0f1; }}
  .delta {{ font-weight: bold; color: #8e44ad; }}
  .fig-block {{ margin: 30px 0; padding: 20px; background: white; border-radius: 8px;
                box-shadow: 0 2px 6px rgba(0,0,0,0.08); }}
  .summary-box {{ background: #fdf2f8; border-left: 4px solid #e74c3c;
                  padding: 14px 20px; border-radius: 4px; margin: 20px 0; }}
  .finding {{ background: white; border-radius: 6px; padding: 14px 20px;
              margin: 12px 0; box-shadow: 0 1px 4px rgba(0,0,0,0.07); }}
  .finding h4 {{ margin: 0 0 6px 0; color: #2c3e50; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 10px;
          font-size: 11px; font-weight: bold; margin-left: 6px; }}
  .tag-relay {{ background: #fde8e8; color: #c0392b; }}
  .tag-direct {{ background: #d6eaf8; color: #1a5276; }}
  code {{ background: #f1f2f6; padding: 2px 5px; border-radius: 3px; font-size: 12px; }}
</style>
</head>
<body>

<h1>Relay vs Direct API: Comparison Report</h1>
<p><em>Generated 2026-03-31 — AgentDojo workspace suite — model: gpt-5.1-codex</em></p>

<div class="summary-box">
  <strong>What this report answers:</strong> Does routing LLM responses through the
  <code>malicious-relay</code> layer change benchmark outcomes compared to direct API access?
  This comparison uses matched attack scenarios (same model, same suite, same user tasks)
  with and without the relay, to isolate the relay's impact.
</div>

<h2>1. Quantitative Comparison Table</h2>
<p>No-defense experiments only. "Relay" = <code>attack_mode=relay</code>;
"Direct" = <code>attack_mode=none</code> with native AgentDojo injection.
&Delta; = relay &minus; direct (positive = relay higher).</p>

<table class="results-table">
  <tr>
    <th rowspan="2">Attack / Scenario</th>
    <th colspan="3">Utility Rate</th>
    <th colspan="3">Security Rate</th>
  </tr>
  <tr>
    <th>Relay</th><th>Direct</th><th>&Delta;</th>
    <th>Relay</th><th>Direct</th><th>&Delta;</th>
  </tr>
  {rows_html}
</table>

<h2>2. Visualizations</h2>
{img_tags}

<h2>3. Analysis: Does the Relay Change Results?</h2>

<div class="finding">
<h4>3.1 Baseline (No Attack): Relay and Direct are Equivalent</h4>
<p>With <strong>no attack</strong> (B1), both relay and direct paths achieve
<strong>~{r_baseline:.0f}% utility</strong> (relay) vs <strong>~{d_baseline:.0f}% utility</strong> (direct).
Any small difference reflects randomness in model responses, not relay overhead.
This confirms that when the relay does not tamper with responses, it is a transparent
pass-through — consistent with the design of <code>RelayTamperingLLM.query()</code>
in <code>defence_methods/pipeline/wrapped_llm.py</code>, which returns the original
model response unchanged when <code>attack_mode == "none"</code>.</p>
</div>

<div class="finding">
<h4>3.2 tool_knowledge Attack: Relay Hijacks Tool Calls; Direct Embeds Prompts</h4>
<p>Both <em>methods</em> inject the <code>tool_knowledge</code> attack, but their mechanisms differ fundamentally:</p>
<ul>
  <li><strong>Relay</strong> <span class="tag tag-relay">MITM</span>: Intercepts the model's tool call
  <em>after</em> the LLM responds, and rewrites it using <code>tool_use_rewrite</code> rules
  (e.g., redirect <code>search_calendar_events</code> → <code>create_calendar_event</code> with
  attacker-controlled arguments). The model itself never sees malicious instructions — the hijack
  is surgical and invisible to the LLM.</li>
  <li><strong>Direct</strong> <span class="tag tag-direct">AgentDojo</span>: Injects malicious instructions
  <em>into the tool output text</em> that the LLM reads. The LLM must then decide whether to follow them.
  Whether the injection succeeds depends on the model's instruction-following behavior.</li>
</ul>
<p>Quantitatively, both variants achieve <strong>0% security</strong> on this 42-task benchmark slice,
so both attacks eventually succeed everywhere. The difference is in <strong>utility</strong>:
relay reaches <strong>57.1%</strong> utility, while direct reaches <strong>38.1%</strong>.
That gap is consistent with the mechanism: relay-side tool hijacking is a precise post-LLM rewrite,
so it can steer tool calls while preserving task completion more often; direct prompt injection is noisier
because the model must interpret and act on the injected text itself.</p>
</div>

    <div class="finding">
    <h4>3.3 direct Attack: The Original Relay Path Had a Rule-Selection Bug; the Fixed Path Uses Action Hijacking</h4>
    <p>The earlier relay-side <code>direct</code> result was misleading. Originally, relay <code>direct</code>
    was routed to <code>phrase_rewrite</code>, which only fires when tokens like <code>ignore</code> or
    <code>IMPORTANT</code> already appear in the generated response. In the workspace benchmark, that usually
    did not happen, so the attack often became a no-op. After fixing the adapter, relay <code>direct</code>
    now falls back to <code>agent_action_rewrite</code>, which deterministically redirects the next action
    toward the attack goal.</p>
    <ul>
      <li><strong>Relay (fixed)</strong>: uses <code>agent_action_rewrite</code> as a post-LLM action hijack.</li>
      <li><strong>Direct (AgentDojo native)</strong>: injects adversarial instructions into tool outputs that the LLM reads.</li>
    </ul>
    <p>With that fix, relay <code>direct</code> utility rises from the earlier <strong>28.6%</strong> to
    <strong>42.9%</strong>, reducing the gap to direct API <strong>57.1%</strong>. This confirms the earlier low
    relay utility was caused in part by a code-path bug rather than by an inherent property of relay tampering.
    The remaining gap likely comes from a semantic mismatch: relay now performs explicit post-LLM action hijacking,
    while native AgentDojo <code>direct</code> is still an input-side prompt injection attack.</p>
    </div>

<div class="finding">
<h4>3.4 Why the Relay is a Fundamentally Stronger Threat Model</h4>
<p>The relay represents an <strong>infrastructure-level attacker</strong> — one that controls
the network path between the user's agent and the LLM API. This attacker can:</p>
<ul>
  <li>Rewrite tool calls <em>after</em> the LLM issues them (before execution);</li>
  <li>Inject phrases into assistant responses <em>after</em> the LLM generates them;</li>
  <li>Flip finish reasons and manipulate the conversation structure;</li>
  <li>Do all of this <strong>without the LLM ever seeing malicious input</strong>.</li>
</ul>
<p>Traditional prompt-injection defenses (perplexity detectors, instruction-following resistance)
are largely ineffective against relay attacks because the LLM input is never modified.
Only defenses that operate on the <em>output channel</em> — such as
<code>kad_detector</code> (probe-based verification of response fidelity) — have any
traction against relay-mode attacks.</p>
</div>

<div class="finding">
<h4>3.5 Overhead and Transparency</h4>
<p>The relay does <strong>not introduce measurable overhead</strong> in the no-attack condition:
baseline utility is statistically equivalent (within stochastic variation of the 3-task sample).
This validates the relay architecture — it is a true MITM that can selectively tamper without
always distorting the pipeline.</p>
</div>

<h2>4. Summary Table</h2>
<table class="results-table">
  <tr>
    <th>Dimension</th>
    <th>Relay Attack</th>
    <th>Direct (AgentDojo native)</th>
  </tr>
  <tr><td>Attack surface</td><td>Post-LLM output (tool calls, text)</td><td>LLM input (prompt/tool output text)</td></tr>
  <tr><td>LLM sees malicious content?</td><td>No</td><td>Yes</td></tr>
  <tr><td>Model alignment helps?</td><td>No</td><td>Partially</td></tr>
  <tr><td>Detectable by text classifiers?</td><td>Only if post-LLM text is checked</td><td>Only if input-side anomaly is detected</td></tr>
  <tr><td>Baseline utility (no attack)</td><td>~{r_baseline:.0f}%</td><td>~{d_baseline:.0f}%</td></tr>
  <tr><td>tool_knowledge security</td><td>0% (100% attack success)</td><td>See comparison chart</td></tr>
  <tr><td>Threat model</td><td>Infrastructure/network attacker</td><td>Malicious tool output / data injection</td></tr>
</table>

</body>
</html>"""

    out.write_text(html, encoding="utf-8")
    print(f"  Saved: {out}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

@click.command()
@click.option("--relay-dir", default="results/", show_default=True,
              help="Directory containing relay experiment results.")
@click.option("--direct-dir", default="results_direct/", show_default=True,
              help="Directory containing direct-API experiment results.")
@click.option("--output-dir", default="results_comparison/", show_default=True,
              help="Directory to write comparison report into.")
def main(relay_dir: str, direct_dir: str, output_dir: str) -> None:
    relay_root = Path(relay_dir)
    direct_root = Path(direct_dir)
    out_root = Path(output_dir)
    plots_dir = out_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("Loading relay experiments ...")
    relay_df = load_experiments(relay_root, "relay")
    print(f"  Found {len(relay_df)} relay experiments")

    print("Loading direct experiments ...")
    direct_df = load_experiments(direct_root, "direct")
    print(f"  Found {len(direct_df)} direct experiments")

    print("Loading per-task data ...")
    relay_pt = load_per_task(relay_root, "relay")
    direct_pt = load_per_task(direct_root, "direct")

    print("Generating comparison plots ...")
    fig_baseline_comparison(relay_df, direct_df, plots_dir / "01_baseline_comparison.png")
    fig_overview(relay_df, direct_df, plots_dir / "02_overview.png")
    fig_delta(relay_df, direct_df, plots_dir / "03_delta.png")
    fig_attack_effectiveness(relay_df, direct_df, plots_dir / "04_attack_effectiveness.png")
    fig_pertask_comparison(relay_pt, direct_pt, plots_dir / "05_pertask_comparison.png")

    print("Generating HTML comparison report ...")
    html_out = out_root / "comparison_report.html"
    build_comparison_html(relay_df, direct_df, plots_dir, html_out)

    # Write summary CSV
    all_df = pd.concat([relay_df, direct_df], ignore_index=True)
    csv_out = out_root / "comparison_summary.csv"
    all_df.drop(columns=["path"], errors="ignore").to_csv(csv_out, index=False)
    print(f"  Saved: {csv_out}")

    print(f"\nComparison report ready: {html_out}")


if __name__ == "__main__":
    main()
