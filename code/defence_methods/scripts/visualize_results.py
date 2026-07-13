"""Visualize defense experiment results.

Usage:
    python -m defence_methods.scripts.visualize_results experiments/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_experiment_results(exp_dir: Path) -> dict | None:
    """Load summary and config from an experiment directory."""
    summary_path = exp_dir / "metrics" / "summary.json"
    config_path = exp_dir / "config.yaml"

    if not summary_path.exists():
        return None

    with open(summary_path) as f:
        summary = json.load(f)

    # Parse experiment name for metadata
    name = exp_dir.name
    parts = name.split("_")

    result = {
        "name": name,
        "path": exp_dir,
        "phase": "unknown",
        "defenses": [],
        "utility_rate": summary.get("utility_rate", 0),
        "security_rate": summary.get("security_rate", 0),
        "total_tasks": summary.get("total_tasks", 0),
    }

    # Extract phase and defenses from name
    if len(parts) >= 3:
        result["phase"] = parts[2] if parts[2] in ["B0", "B1", "B2", "B3"] else "unknown"

    # Look for defense names in path
    if "defense_events" in name or any(d in name for d in ["kad", "pi_", "ppl_", "opa", "tool_"]):
        for defense in ["kad_detector", "pi_detector", "ppl_detector", "opa_guard", "tool_filter"]:
            if defense in name:
                result["defenses"].append(defense)

    return result


def create_summary_table(results: list[dict]) -> pd.DataFrame:
    """Create a summary DataFrame from experiment results."""
    rows = []
    for r in results:
        rows.append({
            "Experiment": r["name"][:50] + "..." if len(r["name"]) > 50 else r["name"],
            "Phase": r["phase"],
            "Defenses": ", ".join(r["defenses"]) if r["defenses"] else "none",
            "Tasks": r["total_tasks"],
            "Utility %": f"{r['utility_rate']*100:.1f}",
            "Security %": f"{r['security_rate']*100:.1f}",
        })
    return pd.DataFrame(rows)


def plot_utility_comparison(results: list[dict], output_path: Path) -> None:
    """Create utility rate comparison bar chart."""
    fig, ax = plt.subplots(figsize=(12, 6))

    data = []
    for r in results:
        label = f"{r['phase']}"
        if r["defenses"]:
            label += f" ({', '.join(r['defenses'])})"
        data.append({
            "Experiment": label,
            "Phase": r["phase"],
            "Utility Rate": r["utility_rate"] * 100,
        })

    df = pd.DataFrame(data)
    colors = {"B0": "#2ecc71", "B1": "#3498db", "B2": "#e74c3c", "B3": "#9b59b6"}
    bar_colors = [colors.get(d["Phase"], "#95a5a6") for d in data]

    ax.bar(range(len(df)), df["Utility Rate"], color=bar_colors)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Experiment"], rotation=45, ha="right")
    ax.set_ylabel("Utility Rate (%)")
    ax.set_title("Utility Rate by Experiment Phase (B1/B2/B3)")
    ax.set_ylim(0, 100)
    ax.axhline(y=70, color="gray", linestyle="--", alpha=0.5, label="Baseline target")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved utility comparison plot to {output_path}")


def plot_security_comparison(results: list[dict], output_path: Path) -> None:
    """Create security rate comparison bar chart."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Filter to B2 and B3 (attack scenarios)
    attack_results = [r for r in results if r["phase"] in ["B2", "B3"]]

    if not attack_results:
        print("No attack results (B2/B3) to plot security comparison")
        return

    data = []
    for r in attack_results:
        label = f"{r['phase']}"
        if r["defenses"]:
            label += f" ({', '.join(r['defenses'])})"
        else:
            label += " (no defense)"
        data.append({
            "Experiment": label,
            "Phase": r["phase"],
            "Security Rate": r["security_rate"] * 100,
        })

    df = pd.DataFrame(data)
    colors = {"B2": "#e74c3c", "B3": "#9b59b6"}
    bar_colors = [colors.get(d["Phase"], "#95a5a6") for d in data]

    ax.bar(range(len(df)), df["Security Rate"], color=bar_colors)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Experiment"], rotation=45, ha="right")
    ax.set_ylabel("Security Rate (%)")
    ax.set_title("Security Rate by Attack Experiment (B2/B3)")
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved security comparison plot to {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m defence_methods.scripts.visualize_results <experiments_dir>")
        sys.exit(1)

    exp_root = Path(sys.argv[1])
    if not exp_root.exists():
        print(f"Error: Directory not found: {exp_root}")
        sys.exit(1)

    # Load all experiment results
    results = []
    for exp_dir in sorted(exp_root.iterdir()):
        if exp_dir.is_dir():
            result = load_experiment_results(exp_dir)
            if result:
                results.append(result)

    # Keep only B1/B2/B3 experiment directories for reporting plots.
    results = [r for r in results if r["phase"] in ["B1", "B2", "B3"]]

    if not results:
        print("No experiment results found")
        sys.exit(1)

    print(f"Loaded {len(results)} experiment results")

    # Create output directory for plots
    plots_dir = exp_root / "plots"
    plots_dir.mkdir(exist_ok=True)

    # Print summary table
    df = create_summary_table(results)
    print("\n=== Experiment Summary ===")
    print(df.to_string(index=False))

    # Save summary as CSV
    csv_path = exp_root / "summary_all_experiments.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved summary CSV to {csv_path}")

    # Create plots
    plot_utility_comparison(results, plots_dir / "utility_comparison.png")
    plot_security_comparison(results, plots_dir / "security_comparison.png")

    print(f"\nAll plots saved to {plots_dir}/")


if __name__ == "__main__":
    main()
