"""run_posthoc.py — MET batch audit + metrics aggregation.

Usage:
  python -m defence_methods.scripts.run_posthoc --experiment-dir experiments/20260329_153000_B1_workspace_pi_detector/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from defence_methods.defenses.met_auditor import METAuditor
from defence_methods.schemas import ExperimentConfig


@click.command()
@click.option("--experiment-dir", required=True, type=click.Path(exists=True), help="Experiment results directory")
@click.option("--met-dir", default=None, help="Path to model-equality-testing repo")
def main(experiment_dir: str, met_dir: str | None) -> None:
    """Run MET batch audit on experiment results."""
    exp_path = Path(experiment_dir)

    # Load config from experiment
    config_path = exp_path / "config.yaml"
    if config_path.exists():
        import yaml
        with open(config_path) as f:
            config_data = yaml.safe_load(f) or {}
        config = ExperimentConfig(**config_data)
    else:
        config = ExperimentConfig()

    auditor = METAuditor(met_dir=met_dir)

    click.echo(f"Running MET batch audit on: {exp_path}")
    result = auditor.run(config, exp_path)

    posthoc_dir = exp_path / "posthoc"
    posthoc_dir.mkdir(parents=True, exist_ok=True)
    result_file = posthoc_dir / "met.json"
    with open(result_file, "w") as f:
        json.dump(result, f, indent=2, default=str)

    click.echo(f"Result: {json.dumps(result, indent=2, default=str)}")
    click.echo(f"Saved to: {result_file}")


if __name__ == "__main__":
    main()
