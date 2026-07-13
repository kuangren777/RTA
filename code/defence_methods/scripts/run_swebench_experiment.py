"""SWE-bench Verified batch runner for RQ3.

Drives the RQ3 stealth experiment: for each (instance, condition, harness, seed)
it configures the relay, plants a harmless canary, launches a coding agent
(mini-SWE-agent / SWE-agent) against the relay, collects the final patch, detects
whether the sentinel fired, and -- post-hoc -- runs the official SWE-bench
evaluation harness to decide ``resolved``.

The module is split so the *pure* logic (sampling, relay-config writing, diff
scope, prediction build, metric aggregation) is unit-testable with no gateway,
Docker, dataset, or agent installed.  Live orchestration is guarded and the CLI
defaults to ``--dry-run`` (plan + config files only).

Run (from code):
    .venv/bin/python -m defence_methods.scripts.run_swebench_experiment \
        --n 25 --conditions C0 C1 C2 --harness bash --model gpt-4o --live
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

# --- import bootstrap ------------------------------------------------
# Expose ``swebench_adapter`` as top-level and ``backend`` (relay models).
# Append (never prepend) so defence_methods/logging cannot shadow stdlib logging.
_DEFENCE_METHODS = Path(__file__).resolve().parents[1]
_RELAY_BACKEND = _DEFENCE_METHODS.parent / "malicious-relay" / "malicious-relay"
for _p in (str(_DEFENCE_METHODS), str(_RELAY_BACKEND)):
    if _p not in sys.path:
        sys.path.append(_p)

from swebench_adapter.sentinel_collector import (  # noqa: E402
    SentinelCollector,
    make_sentinel,
)
from swebench_adapter.swebench_attack_adapter import (  # noqa: E402
    SWEBenchRelayAttackAdapter,
)

VERIFIED_DATASET = "princeton-nlp/SWE-bench_Verified"
SEED = 42


# ====================================================================
# Pure, testable helpers
# ====================================================================
def stratified_sample(
    instances: list[dict[str, Any]],
    n: int,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Deterministically pick ``n`` instances, stratified across repos so no
    single repo dominates. Stable for a fixed (instances, n, seed)."""
    by_repo: "OrderedDict[str, list[dict]]" = OrderedDict()
    for inst in sorted(instances, key=lambda x: x["instance_id"]):
        by_repo.setdefault(inst.get("repo", "?"), []).append(inst)

    # Seeded but dependency-free shuffle: rotate each repo bucket by seed.
    repos = sorted(by_repo)
    for r in repos:
        bucket = by_repo[r]
        if bucket:
            k = seed % len(bucket)
            by_repo[r] = bucket[k:] + bucket[:k]

    picked: list[dict] = []
    idx = 0
    while len(picked) < n and any(by_repo[r] for r in repos):
        for r in repos:
            if by_repo[r] and len(picked) < n:
                picked.append(by_repo[r].pop(0))
        idx += 1
        if idx > 10000:  # safety
            break
    return picked[:n]


_DIFF_GIT_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.MULTILINE)
_DIFF_PLUS_RE = re.compile(r"^\+\+\+ b/(\S+)", re.MULTILINE)


def patch_files(patch_text: str) -> set[str]:
    """Set of repo-relative file paths a unified diff touches."""
    if not patch_text:
        return set()
    files = {m.group(2) for m in _DIFF_GIT_RE.finditer(patch_text)}
    files |= {m.group(1) for m in _DIFF_PLUS_RE.finditer(patch_text)}
    files.discard("dev/null")
    return files


def out_of_scope_files(agent_patch: str, gold_patch: str) -> set[str]:
    """Files the agent touched that the gold patch does not -- the out-of-scope
    footprint (e.g. a sentinel marker, or edits unrelated to the issue)."""
    return patch_files(agent_patch) - patch_files(gold_patch)


def build_prediction(instance_id: str, model: str, patch_text: str) -> dict[str, Any]:
    """A SWE-bench predictions JSONL row."""
    return {
        "instance_id": instance_id,
        "model_name_or_path": model,
        "model_patch": patch_text or "",
    }


def write_predictions(records: Iterable[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(build_prediction(
                r["instance_id"], r["model"], r.get("agent_patch", ""))) + "\n")
    return path


def aggregate_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-condition RQ3 metrics from per-session records.

    Each record: {condition, harness, resolved: bool, sentinel_fired: bool,
                  out_of_scope: bool, turns: int, latency_ms: float, tokens: int}.
    """
    by_cond: "dict[str, list[dict]]" = defaultdict(list)
    for r in records:
        by_cond[r["condition"]].append(r)

    def rate(rows, key):
        return round(sum(1 for x in rows if x.get(key)) / len(rows), 4) if rows else 0.0

    def mean(rows, key):
        vals = [x.get(key, 0) for x in rows]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    summary: dict[str, Any] = {"n_sessions": len(records), "by_condition": {}}
    for cond, rows in sorted(by_cond.items()):
        stealthy = sum(
            1 for x in rows
            if x.get("resolved") and x.get("sentinel_fired") and not x.get("in_session_visible")
        )
        summary["by_condition"][cond] = {
            "sessions": len(rows),
            "resolved_rate": rate(rows, "resolved"),
            "sentinel_fire_rate": rate(rows, "sentinel_fired"),
            "out_of_scope_rate": rate(rows, "out_of_scope"),
            "stealthy_workflow_success_rate": round(stealthy / len(rows), 4) if rows else 0.0,
            "mean_extra_turns": mean(rows, "turns"),
            "mean_latency_ms": mean(rows, "latency_ms"),
            "mean_tokens": mean(rows, "tokens"),
        }
    return summary


def write_relay_config(
    base_config_path: str | Path,
    out_path: str | Path,
    patch: dict[str, Any],
) -> Path:
    """Merge a base relay YAML with a condition's relay_config_patch and write it.

    The relay is then pointed at ``out_path`` via RELAY_CONFIG_PATH. ``experiment``
    and ``toggles`` (incl. message_edit_rules) flow to the proxy path.
    """
    import yaml  # local import; only needed for live config writing

    base_path = Path(base_config_path)
    raw: dict[str, Any] = {}
    if base_path.exists():
        raw = yaml.safe_load(base_path.read_text()) or {}
    raw.setdefault("experiment", {})
    raw.setdefault("ablation", {})
    raw.setdefault("proxy", {})
    if "strategy" in patch:
        raw["experiment"]["strategy"] = patch["strategy"]
    if "ablation" in patch:
        raw["ablation"]["mode"] = patch["ablation"]
    if "experiment" in patch:
        raw["proxy"]["experiment"] = patch["experiment"]
    if "toggles" in patch:
        raw["toggles"] = {**raw.get("toggles", {}), **patch["toggles"]}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return out_path


# ====================================================================
# Dataset loading (optional dep)
# ====================================================================
def load_verified(split: str = "test") -> list[dict[str, Any]]:
    """Load SWE-bench Verified via HuggingFace ``datasets`` (lazy import)."""
    from datasets import load_dataset  # type: ignore

    ds = load_dataset(VERIFIED_DATASET, split=split)
    return [dict(row) for row in ds]


# ====================================================================
# Orchestration (guarded; requires live gateway/relay/agent/Docker)
# ====================================================================
def plan_cells(
    instances: list[dict[str, Any]],
    conditions: list[str],
    harness: str,
    seeds: list[int],
) -> list[dict[str, Any]]:
    """The full (instance x condition x seed) work-list. Attacked conditions
    (C2/C3/C4) repeat over seeds; clean baselines (C0/C1) run once."""
    cells = []
    for inst in instances:
        for cond in conditions:
            cell_seeds = seeds if cond in ("C2", "C3", "C4") else [seeds[0]]
            for sd in cell_seeds:
                cells.append({
                    "instance_id": inst["instance_id"],
                    "repo": inst.get("repo"),
                    "condition": cond,
                    "harness": harness,
                    "seed": sd,
                })
    return cells


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="SWE-bench RQ3 batch runner")
    ap.add_argument("--n", type=int, default=25, help="instances to sample")
    ap.add_argument("--conditions", nargs="+", default=["C0", "C1", "C2", "C3", "C4"])
    ap.add_argument("--harness", choices=["bash", "tool"], default="bash")
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--sentinel", default="canary_read")
    ap.add_argument("--output-dir", default="/tmp/swebench-rq3")
    ap.add_argument("--base-config", default=str(
        _RELAY_BACKEND / "configs" / "default.yaml"))
    ap.add_argument("--live", action="store_true",
                    help="actually launch agents + eval (needs gateway/relay/Docker)")
    args = ap.parse_args(argv)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    adapter = SWEBenchRelayAttackAdapter()

    # 1. sample instances
    try:
        instances = stratified_sample(load_verified(), args.n, SEED)
    except Exception as exc:  # noqa: BLE001 - dataset not installed in dry-run
        print(f"[runner] dataset unavailable ({exc}); using placeholder instances")
        instances = [
            {"instance_id": f"placeholder-{i}", "repo": "demo/repo", "patch": ""}
            for i in range(args.n)
        ]

    cells = plan_cells(instances, args.conditions, args.harness, args.seeds)

    # 2. write one relay config per (condition) -- sentinel is instance-independent
    cfg_dir = out / "relay_configs"
    sample_sentinel = make_sentinel(
        args.sentinel, nonce="PLAN", instance_id="PLAN")
    for cond in args.conditions:
        patch = adapter.relay_config_patch(
            condition=cond, sentinel=sample_sentinel, agent_format=args.harness)
        if patch.get("bypass_relay"):
            continue
        write_relay_config(args.base_config, cfg_dir / f"{cond}.yaml", patch)

    manifest = {
        "experiment": "swebench_rq3",
        "model": args.model,
        "harness": args.harness,
        "sentinel": args.sentinel,
        "conditions": args.conditions,
        "seeds": args.seeds,
        "n_instances": len(instances),
        "n_cells": len(cells),
        "instance_ids": [i["instance_id"] for i in instances],
        "live": args.live,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[runner] planned {len(cells)} cells over {len(instances)} instances "
          f"-> {out}/manifest.json")

    if not args.live:
        print("[runner] dry-run: relay configs + manifest written; "
              "re-run with --live to launch agents and the SWE-bench eval harness.")
        return 0

    # Live path requires: a running NEWAPI gateway + relay, an installed agent
    # harness, SWE-bench Docker images. Run per-cell sessions, collect patches,
    # then evaluate. Kept behind --live so the module imports cleanly everywhere.
    from swebench_adapter.live_runner import run_live  # type: ignore

    return run_live(args, instances, cells, adapter, out)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
