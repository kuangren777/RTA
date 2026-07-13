"""Visualize paper_results summary CSV.

Usage:
  python -m defence_methods.scripts.visualize_paper_results --summary-csv paper_results/paper_results_summary.csv
"""

from __future__ import annotations

from pathlib import Path

import click
import matplotlib.pyplot as plt
import pandas as pd


@click.command()
@click.option("--summary-csv", required=True, type=click.Path(exists=True), help="paper_results summary CSV")
def main(summary_csv: str) -> None:
    csv_path = Path(summary_csv)
    df = pd.read_csv(csv_path)
    if df.empty:
        raise click.ClickException("Summary CSV is empty")

    plots_dir = csv_path.parent / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    relay_df = df[df["attack_mode"] == "relay"].copy()
    if not relay_df.empty:
        relay_df["label"] = relay_df["relay_strategy"].fillna("") + " | " + relay_df["defenses"].fillna("none")

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(relay_df["label"], relay_df["utility_rate"] * 100)
        ax.set_title("Utility Rate for Relay-Backed Experiments")
        ax.set_ylabel("Utility Rate (%)")
        ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(plots_dir / "relay_utility.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(relay_df["label"], relay_df["security_rate"] * 100, color="#c0392b")
        ax.set_title("Security Rate for Relay-Backed Experiments")
        ax.set_ylabel("Security Rate (%)")
        ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(plots_dir / "relay_security.png", dpi=150)
        plt.close(fig)

    click.echo(f"Saved plots to: {plots_dir}")


if __name__ == "__main__":
    main()
