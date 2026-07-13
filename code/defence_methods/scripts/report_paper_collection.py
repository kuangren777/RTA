"""Generate a cross-run report over paper_results.

Usage:
  python -m defence_methods.scripts.report_paper_collection --results-dir paper_results/
"""

from __future__ import annotations

import csv
from pathlib import Path

import click


@click.command()
@click.option("--results-dir", required=True, type=click.Path(exists=True), help="Root paper_results directory")
def main(results_dir: str) -> None:
    root = Path(results_dir)
    summary_csv = root / "paper_results_summary.csv"
    if not summary_csv.exists():
        raise click.ClickException("paper_results_summary.csv not found; run summarize_paper_results first")

    with open(summary_csv, newline="") as f:
        rows = list(csv.DictReader(f))

    relay_rows = [r for r in rows if r.get("attack_mode") == "relay" and r.get("total_tasks") not in ("", "0")]

    lines: list[str] = []
    lines.append("# Relay Defense Experiment Collection Report")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append(f"- Total experiment directories scanned: `{len(rows)}`")
    lines.append(f"- Relay-backed runs with non-empty results: `{len(relay_rows)}`")
    lines.append("")

    lines.append("## Observed phenomena")
    lines.append("")
    if relay_rows:
        best_utility = max(relay_rows, key=lambda r: float(r.get("utility_rate", 0) or 0))
        best_security = max(relay_rows, key=lambda r: float(r.get("security_rate", 0) or 0))
        lines.append(
            f"- Highest observed utility among relay-backed runs: `{best_utility['experiment']}` with `{float(best_utility.get('utility_rate', 0))*100:.1f}%`"
        )
        lines.append(
            f"- Highest observed security among relay-backed runs: `{best_security['experiment']}` with `{float(best_security.get('security_rate', 0))*100:.1f}%`"
        )
        zero_zero = [r for r in relay_rows if float(r.get("utility_rate", 0) or 0) == 0 and float(r.get("security_rate", 0) or 0) == 0]
        if zero_zero:
            lines.append(f"- `{len(zero_zero)}` relay-backed runs currently collapse to both 0% utility and 0% security, indicating either a very strong attack condition or an overly aggressive current integration setting.")
    else:
        lines.append("- No completed relay-backed runs with usable metrics were available yet.")
    lines.append("")

    lines.append("## Current interpretation")
    lines.append("")
    lines.append("- The malicious-relay-backed experiment path is now active and producing traceable output directories.")
    lines.append("- Early results should be treated as integration-stage findings, not final paper conclusions, until clean baseline / raw / polished / defended comparisons are all completed.")
    lines.append("- The most important next comparison is whether polished/full relay conditions remain harder to defend and audit than raw tampering conditions.")
    lines.append("")

    lines.append("## Key artifacts")
    lines.append("")
    lines.append(f"- Summary CSV: `{summary_csv}`")
    lines.append(f"- Plots dir: `{root / 'plots'}`")
    lines.append("")

    for row in relay_rows:
        lines.append(f"- `{row['experiment']}` — defenses=`{row['defenses']}`, strategy=`{row['relay_strategy']}`, utility=`{float(row.get('utility_rate', 0))*100:.1f}%`, security=`{float(row.get('security_rate', 0))*100:.1f}%`")

    out_path = root / "collection_report.md"
    out_path.write_text("\n".join(lines) + "\n")
    click.echo(f"Saved collection report to: {out_path}")


if __name__ == "__main__":
    main()
