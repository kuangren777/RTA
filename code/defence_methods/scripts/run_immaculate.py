"""run_immaculate.py — standalone script for Immaculate batch auditing.

Usage:
  python -m defence_methods.scripts.run_immaculate \
      --immaculate-log-dir /path/to/immaculate/logs \
      --output-dir experiments/immaculate_baseline/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from dotenv import load_dotenv

_env_path = Path(__file__).resolve().parents[2] / "defence_methods" / ".env"
load_dotenv(_env_path)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from defence_methods.defenses.immaculate_auditor import ImmaculateAuditor
from defence_methods.schemas import ExperimentConfig


@click.command()
@click.option("--immaculate-log-dir", required=True, help="Directory containing Immaculate self.pkl logs")
@click.option("--immaculate-reference-log-dir", default=None, help="Reference Immaculate self.pkl log directory")
@click.option("--output-dir", default="experiments/immaculate_baseline/", help="Output directory")
@click.option("--immaculate-dir", default=None, help="Path to Immaculate repo")
def main(
    immaculate_log_dir: str,
    immaculate_reference_log_dir: str | None,
    output_dir: str,
    immaculate_dir: str | None,
) -> None:
    """Run Immaculate batch auditing over verification logs."""
    config = ExperimentConfig(
        immaculate_log_dir=immaculate_log_dir,
        immaculate_reference_log_dir=immaculate_reference_log_dir,
    )
    auditor = ImmaculateAuditor(immaculate_dir=immaculate_dir)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    click.echo(f"Running Immaculate batch audit on log dir: {immaculate_log_dir}")
    result = auditor.run(config, out_path)

    result_file = out_path / "immaculate.json"
    with open(result_file, "w") as f:
        json.dump(result, f, indent=2, default=str)

    click.echo(f"Result: {json.dumps(result, indent=2, default=str)}")
    click.echo(f"Saved to: {result_file}")


if __name__ == "__main__":
    main()
