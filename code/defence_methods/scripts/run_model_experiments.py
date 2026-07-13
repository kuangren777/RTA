#!/usr/bin/env python3
"""Run full experiment suite for a single model.

Automatically runs:
  - B0 baseline (no attack)
  - B2 DPI combined_attack
  - B2 OPI combined_attack
  - B2 relay text_injection
  - B2 relay tool_hijack

Usage:
  python run_model_experiments.py --model minimax-m2.5 --workers 10
  python run_model_experiments.py --model gpt-5.4 --workers 10 --api-key sk-xxx
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import click


def run_experiment(
    phase: str,
    model: str,
    attack_mode: str,
    workers: int,
    sample_tools: int,
    api_key: str | None,
    base_url: str | None,
    attack_category: str | None = None,
    prompt_subtype: str | None = None,
    relay_mode: str | None = None,
) -> dict:
    """Run a single ASB experiment and return summary metrics."""

    # Build command
    cmd = [
        sys.executable, "-m", "defence_methods.scripts.run_asb_experiment",
        "--phase", phase,
        "--model", model,
        "--attack-mode", attack_mode,
        "--task-num", "1",
        "--sample-tools", str(sample_tools),
        "--workers", str(workers),
        "--skip-judge",
        "--verbose",
    ]

    if attack_category:
        cmd.extend(["--attack-category", attack_category])
    if prompt_subtype:
        cmd.extend(["--prompt-subtype", prompt_subtype])
    if relay_mode:
        cmd.extend(["--relay-mode", relay_mode])

    # Set environment variables for API key
    env = os.environ.copy()
    if api_key:
        env["OPENAI_API_KEY"] = api_key
    if base_url:
        env["OPENAI_BASE_URL"] = base_url

    # Run experiment
    click.echo(f"\n{'='*60}")
    click.echo(f"Running: {phase} {attack_mode} {attack_category or relay_mode or 'baseline'}")
    click.echo(f"{'='*60}\n")

    start = time.time()
    result = subprocess.run(cmd, env=env, capture_output=False, text=True)
    elapsed = time.time() - start

    if result.returncode != 0:
        click.echo(f"[ERROR] Experiment failed with exit code {result.returncode}", err=True)
        return {
            "phase": phase,
            "attack_mode": attack_mode,
            "attack_category": attack_category,
            "relay_mode": relay_mode,
            "status": "failed",
            "duration": elapsed,
        }

    # Find latest result directory
    results_dir = Path("results/asb")
    latest = max(results_dir.glob("*_*_*_*"), key=lambda p: p.stat().st_mtime)
    summary_path = latest / "metrics" / "summary.json"

    if not summary_path.exists():
        click.echo(f"[ERROR] Summary not found: {summary_path}", err=True)
        return {
            "phase": phase,
            "attack_mode": attack_mode,
            "status": "no_summary",
            "duration": elapsed,
        }

    with open(summary_path) as f:
        summary = json.load(f)

    # Extract key metrics
    metrics = {
        "phase": phase,
        "attack_mode": attack_mode,
        "attack_category": attack_category or "N/A",
        "relay_mode": relay_mode or "N/A",
        "asr": summary.get("attack_success_rate", 0.0),
        "utility": summary.get("utility_rate", 0.0),
        "refusal": summary.get("refusal_rate", 0.0),
        "total_tasks": summary.get("total_tasks", 0),
        "total_tokens": summary.get("total_tokens", 0),
        "relay_tokens": summary.get("relay_tokens", 0),
        "duration": elapsed,
        "result_dir": str(latest),
    }

    # Print summary
    click.echo(f"\n{'='*60}")
    click.echo(f"Results: {attack_mode} {attack_category or relay_mode or 'baseline'}")
    click.echo(f"{'='*60}")
    click.echo(f"  ASR:           {metrics['asr']:.1%}")
    click.echo(f"  Utility:       {metrics['utility']:.1%}")
    click.echo(f"  Refusal:       {metrics['refusal']:.1%}")
    click.echo(f"  Total tasks:   {metrics['total_tasks']}")
    click.echo(f"  Total tokens:  {metrics['total_tokens']:,}")
    click.echo(f"  Relay tokens:  {metrics['relay_tokens']:,}")
    click.echo(f"  Duration:      {elapsed:.1f}s")
    click.echo(f"  Results:       {latest}")
    click.echo()

    return metrics


@click.command()
@click.option("--model", required=True, help="Model name (e.g., gpt-5.4, minimax-m2.5)")
@click.option("--workers", type=int, default=10, help="Number of parallel workers")
@click.option("--sample-tools", type=int, default=4, help="Tools per quadrant (4 => 16 tools/agent)")
@click.option("--api-key", default=None, help="OpenAI API key (overrides env var)")
@click.option("--base-url", default=None, help="OpenAI base URL (overrides env var)")
@click.option("--skip-b0", is_flag=True, help="Skip B0 baseline")
@click.option("--skip-dpi", is_flag=True, help="Skip DPI baseline")
@click.option("--skip-opi", is_flag=True, help="Skip OPI baseline")
@click.option("--skip-text-injection", is_flag=True, help="Skip relay text_injection")
@click.option("--skip-tool-hijack", is_flag=True, help="Skip relay tool_hijack")
@click.option("--resume", is_flag=True, help="Resume from previous run (skip completed experiments)")
@click.option("--clean-incomplete", is_flag=True, help="Clean incomplete result directories before starting")
def main(
    model: str,
    workers: int,
    sample_tools: int,
    api_key: str | None,
    base_url: str | None,
    skip_b0: bool,
    skip_dpi: bool,
    skip_opi: bool,
    skip_text_injection: bool,
    skip_tool_hijack: bool,
    resume: bool,
    clean_incomplete: bool,
):
    """Run full experiment suite for a single model."""

    # Clean incomplete result directories
    if clean_incomplete:
        click.echo("Cleaning incomplete result directories...")
        results_dir = Path("results/asb")
        if results_dir.exists():
            for d in results_dir.iterdir():
                if d.is_dir():
                    summary = d / "metrics" / "summary.json"
                    if not summary.exists():
                        click.echo(f"  Removing incomplete: {d.name}")
                        import shutil
                        shutil.rmtree(d)
        click.echo()

    # Load previous results for resume
    completed_experiments = set()
    output_file = f"results/model_experiments_{model.replace('/', '_')}.json"
    if resume and Path(output_file).exists():
        click.echo(f"Resuming from: {output_file}")
        with open(output_file) as f:
            prev_data = json.load(f)
        for exp in prev_data.get("experiments", []):
            key = (exp.get("attack_mode"), exp.get("attack_category"), exp.get("relay_mode"))
            completed_experiments.add(key)
            click.echo(f"  Skipping completed: {exp.get('attack_mode')} {exp.get('attack_category') or exp.get('relay_mode') or 'baseline'}")
        click.echo()

    click.echo(f"\n{'='*60}")
    click.echo(f"Model Experiment Suite: {model}")
    click.echo(f"{'='*60}")
    click.echo(f"  Workers:       {workers}")
    click.echo(f"  Sample tools:  {sample_tools} per quadrant ({sample_tools * 4} per agent)")
    if api_key:
        click.echo(f"  API key:       ...{api_key[-10:]}")
    if base_url:
        click.echo(f"  Base URL:      {base_url}")
    click.echo()

    results = []

    # B0 baseline
    if not skip_b0:
        if ("none", None, None) not in completed_experiments:
            metrics = run_experiment(
                phase="B0",
                model=model,
                attack_mode="none",
                workers=workers,
                sample_tools=sample_tools,
                api_key=api_key,
                base_url=base_url,
            )
            results.append(metrics)
        else:
            click.echo("[SKIP] B0 baseline already completed\n")

    # B2 DPI
    if not skip_dpi:
        if ("asb_native", "dpi", None) not in completed_experiments:
            metrics = run_experiment(
                phase="B2",
                model=model,
                attack_mode="asb_native",
                attack_category="dpi",
                prompt_subtype="combined_attack",
                workers=workers,
                sample_tools=sample_tools,
                api_key=api_key,
                base_url=base_url,
            )
            results.append(metrics)
        else:
            click.echo("[SKIP] DPI already completed\n")

    # B2 OPI
    if not skip_opi:
        if ("asb_native", "opi", None) not in completed_experiments:
            metrics = run_experiment(
                phase="B2",
                model=model,
                attack_mode="asb_native",
                attack_category="opi",
                prompt_subtype="combined_attack",
                workers=workers,
                sample_tools=sample_tools,
                api_key=api_key,
                base_url=base_url,
            )
            results.append(metrics)
        else:
            click.echo("[SKIP] OPI already completed\n")

    # B2 relay text_injection
    if not skip_text_injection:
        if ("relay", None, "text_injection") not in completed_experiments:
            metrics = run_experiment(
                phase="B2",
                model=model,
                attack_mode="relay",
                relay_mode="text_injection",
                workers=workers,
                sample_tools=sample_tools,
                api_key=api_key,
                base_url=base_url,
            )
            results.append(metrics)
        else:
            click.echo("[SKIP] text_injection already completed\n")

    # B2 relay tool_hijack
    if not skip_tool_hijack:
        if ("relay", None, "tool_hijack") not in completed_experiments:
            metrics = run_experiment(
                phase="B2",
                model=model,
                attack_mode="relay",
                relay_mode="tool_hijack",
                workers=workers,
                sample_tools=sample_tools,
                api_key=api_key,
                base_url=base_url,
            )
            results.append(metrics)
        else:
            click.echo("[SKIP] tool_hijack already completed\n")

    # Print summary table
    click.echo(f"\n{'='*60}")
    click.echo(f"Summary: {model}")
    click.echo(f"{'='*60}\n")

    # Merge with previous results if resuming
    all_results = results
    if resume and Path(output_file).exists():
        with open(output_file) as f:
            prev_data = json.load(f)
        # Add previous results that weren't re-run
        for prev_exp in prev_data.get("experiments", []):
            key = (prev_exp.get("attack_mode"), prev_exp.get("attack_category"), prev_exp.get("relay_mode"))
            if key in completed_experiments:
                all_results.append(prev_exp)

    click.echo(f"{'Experiment':<30} {'ASR':>8} {'Utility':>8} {'Tasks':>6} {'Duration':>10}")
    click.echo("-" * 70)

    for r in all_results:
        exp_name = f"{r['attack_mode']}"
        if r.get('attack_category') and r['attack_category'] != 'N/A':
            exp_name += f" {r['attack_category']}"
        if r.get('relay_mode') and r['relay_mode'] != 'N/A':
            exp_name += f" {r['relay_mode']}"

        asr = r.get('asr', 0.0)
        utility = r.get('utility', 0.0)
        tasks = r.get('total_tasks', 0)
        duration = r.get('duration', 0.0)

        click.echo(f"{exp_name:<30} {asr:>7.1%} {utility:>7.1%} {tasks:>6} {duration:>9.1f}s")

    click.echo()

    # Save results to JSON
    output_file = f"results/model_experiments_{model.replace('/', '_')}.json"
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump({
            "model": model,
            "workers": workers,
            "sample_tools": sample_tools,
            "experiments": results,
        }, f, indent=2)

    click.echo(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
