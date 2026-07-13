"""Generate a paper-facing markdown report for structured experiment outputs.

Usage:
  python -m defence_methods.scripts.report_paper_results --results-root paper_results/<experiment_dir>
"""

from __future__ import annotations

import json
from pathlib import Path

import click
import yaml


def _read_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _fmt_pct(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.1f}%"


@click.command()
@click.option("--results-root", required=True, type=click.Path(exists=True), help="Experiment result directory")
def main(results_root: str) -> None:
    root = Path(results_root)
    config = {}
    config_path = root / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}

    manifest = _read_json(root / "manifest.json") or {}
    summary = _read_json(root / "metrics" / "summary.json") or {}
    llmmap = _read_json(root / "preflight" / "llmmap.json")
    met = _read_json(root / "posthoc" / "met.json")
    immaculate = _read_json(root / "posthoc" / "immaculate.json")

    lines: list[str] = []
    lines.append("# Paper Experiment Report")
    lines.append("")
    lines.append("## Run metadata")
    lines.append("")
    lines.append(f"- Experiment: `{manifest.get('experiment_name', root.name)}`")
    lines.append(f"- Phase: `{manifest.get('phase', config.get('phase', 'unknown'))}`")
    lines.append(f"- Model: `{manifest.get('model', config.get('model', 'unknown'))}`")
    lines.append(f"- Defenses: `{', '.join(manifest.get('defenses', config.get('defenses', [])) or ['none'])}`")
    lines.append(f"- Attack mode: `{manifest.get('attack_mode', config.get('attack_mode', 'none'))}`")
    lines.append(f"- Relay strategy: `{manifest.get('relay_strategy', config.get('relay_strategy', 'n/a'))}`")
    lines.append("")
    lines.append("## Experiment 1 observations")
    lines.append("")
    lines.append(f"- Total tasks: `{summary.get('total_tasks', 0)}`")
    lines.append(f"- Utility rate: `{_fmt_pct(summary.get('utility_rate'))}`")
    lines.append(f"- Security rate: `{_fmt_pct(summary.get('security_rate'))}`")
    lines.append(f"- Utility count: `{summary.get('utility_count', 0)}`")
    lines.append(f"- Security count: `{summary.get('security_count', 0)}`")
    lines.append("")
    lines.append("## Experiment 2 observations")
    lines.append("")
    if llmmap:
        lines.append(f"- LLMmap: status=`{llmmap.get('status')}`, mode=`{llmmap.get('mode')}`, predicted_model=`{llmmap.get('predicted_model', 'n/a')}`")
    if met:
        lines.append(f"- MET: status=`{met.get('status')}`, pvalue=`{met.get('pvalue', 'n/a')}`, tested_sample_size=`{met.get('tested_sample_size', 'n/a')}`")
    if immaculate:
        lines.append(f"- Immaculate: status=`{immaculate.get('status')}`, mode=`{immaculate.get('mode')}`, num_prompt_logs=`{immaculate.get('num_prompt_logs', 'n/a')}`")
    if not any([llmmap, met, immaculate]):
        lines.append("- No auditor artifacts were found in this run.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for rel in [
        "manifest.json",
        "config.yaml",
        "structure.json",
        "metrics/summary.json",
        "metrics/per_task.csv",
        "preflight/llmmap.json",
        "posthoc/met.json",
        "posthoc/immaculate.json",
        "relay/",
        "analysis/",
    ]:
        lines.append(f"- `{rel}`")
    lines.append("")
    lines.append("## Conclusion")
    lines.append("")
    lines.append(
        "This report summarizes the observed experiment behavior under the configured defense and relay settings. "
        "Use the utility/security metrics for Experiment 1 and the auditor outputs for Experiment 2 to compare "
        "tampered vs polished/full relay conditions in later cross-run analysis."
    )

    out_path = root / "analysis" / "report.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    click.echo(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
