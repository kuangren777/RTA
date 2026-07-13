"""Summarize paper_results experiments into a single CSV.

Usage:
  python -m defence_methods.scripts.summarize_paper_results --results-dir paper_results/
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import click


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


@click.command()
@click.option("--results-dir", required=True, type=click.Path(exists=True), help="Root paper_results directory")
def main(results_dir: str) -> None:
    root = Path(results_dir)
    rows: list[dict[str, object]] = []

    for exp_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest = _read_json(exp_dir / "manifest.json")
        if not manifest:
            continue
        summary = _read_json(exp_dir / "metrics" / "summary.json") or {}
        llmmap = _read_json(exp_dir / "preflight" / "llmmap.json")
        met = _read_json(exp_dir / "posthoc" / "met.json")
        immaculate = _read_json(exp_dir / "posthoc" / "immaculate.json")

        rows.append(
            {
                "experiment": exp_dir.name,
                "phase": manifest.get("phase", ""),
                "model": manifest.get("model", ""),
                "defenses": ", ".join(manifest.get("defenses", [])) if manifest.get("defenses") else "none",
                "attack_mode": manifest.get("attack_mode", ""),
                "attack_name": manifest.get("attack_name", ""),
                "relay_strategy": manifest.get("relay_strategy", ""),
                "total_tasks": summary.get("total_tasks", 0),
                "utility_rate": summary.get("utility_rate", 0.0),
                "security_rate": summary.get("security_rate", 0.0),
                "utility_count": summary.get("utility_count", 0),
                "security_count": summary.get("security_count", 0),
                "llmmap_status": (llmmap or {}).get("status", ""),
                "met_status": (met or {}).get("status", ""),
                "immaculate_status": (immaculate or {}).get("status", ""),
            }
        )

    out_path = root / "paper_results_summary.csv"
    if not rows:
        out_path.write_text("")
        click.echo(f"Saved empty summary to: {out_path}")
        return

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    click.echo(f"Saved summary to: {out_path}")


if __name__ == "__main__":
    main()
