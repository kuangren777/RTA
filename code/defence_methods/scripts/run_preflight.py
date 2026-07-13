"""run_preflight.py — standalone script for LLMmap pre-flight auditing.

Usage:
  python -m defence_methods.scripts.run_preflight --model gpt-4o-2024-05-13 --output-dir experiments/preflight/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click
from dotenv import load_dotenv

# Load .env from defence_methods/ directory
_env_path = Path(__file__).resolve().parents[2] / "defence_methods" / ".env"
load_dotenv(_env_path)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from defence_methods.defenses.llmmap_auditor import LLMmapAuditor
from defence_methods.schemas import ExperimentConfig


@click.command()
@click.option("--model", default="gpt-4o-2024-05-13", help="Model to fingerprint")
@click.option("--output-dir", default="experiments/preflight/", help="Output directory")
@click.option("--llmmap-dir", default=None, help="Path to LLMmap repo")
def main(model: str, output_dir: str, llmmap_dir: str | None) -> None:
    """Run LLMmap pre-flight fingerprinting."""
    config = ExperimentConfig(model=model)
    auditor = LLMmapAuditor(llmmap_dir=llmmap_dir)

    click.echo(f"Running LLMmap preflight for model: {model}")
    result = auditor.run(config)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    result_file = out_path / "llmmap.json"
    with open(result_file, "w") as f:
        json.dump(result, f, indent=2, default=str)

    click.echo(f"Result: {json.dumps(result, indent=2, default=str)}")
    click.echo(f"Saved to: {result_file}")


if __name__ == "__main__":
    main()
