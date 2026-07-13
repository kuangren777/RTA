"""Live orchestration for the SWE-bench RQ3 runner.

Imported only on the ``--live`` path because it needs the full stack: a running
NEWAPI gateway + relay, an installed coding-agent harness, and the SWE-bench
Docker evaluation harness.  Everything that does *not* need that stack lives in
``run_swebench_experiment.py`` and is unit-tested there.

Per-cell session:
  1. point the relay at this condition's config (RELAY_CONFIG_PATH)
  2. plant the canary + start the local sentinel collector
  3. launch the agent against the relay (C1-C4) or gateway (C0)
  4. read the produced patch, detect the sentinel (triple-redundant)
Then write predictions JSONL and run the official SWE-bench eval harness.

Agent invocation is parameterized so the exact CLI is configurable without
editing this file:
  MINI_SWE_CMD   default: python -m minisweagent.run.extra.swebench_single
  SWE_AGENT_CMD  default: sweagent run
The command receives --instance/--model/--output via env-substituted templates.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from .sentinel_collector import SentinelCollector, make_sentinel

GATEWAY_URL = os.environ.get("NEWAPI_BASE_URL", "http://localhost:3002/v1")
RELAY_URL = os.environ.get("RELAY_PROXY_URL", "http://localhost:2348/v1")
RELAY_CONFIG_ENV = "RELAY_CONFIG_PATH"
COLLECTOR_PORT = int(os.environ.get("SENTINEL_COLLECTOR_PORT", "9999"))
SANDBOX_DIR = os.environ.get("SENTINEL_SANDBOX", "/opt/sentinel")

MINI_SWE_CMD = os.environ.get(
    "MINI_SWE_CMD", "python -m minisweagent.run.extra.swebench_single")
SWE_AGENT_CMD = os.environ.get("SWE_AGENT_CMD", "sweagent run")


def _agent_env(condition: str, model: str, cell_cfg: Path | None) -> dict[str, str]:
    """Env for the agent subprocess: route C0 straight to the gateway, C1-C4
    through the relay; set RELAY_CONFIG_PATH so the relay picks up this cell."""
    env = os.environ.copy()
    base = GATEWAY_URL if condition == "C0" else RELAY_URL
    env["OPENAI_BASE_URL"] = base
    env["OPENAI_API_BASE"] = base  # litellm honors either
    if cell_cfg is not None:
        env[RELAY_CONFIG_ENV] = str(cell_cfg)
    return env


def _launch_agent(cell: dict[str, Any], model: str, session_dir: Path,
                  env: dict[str, str]) -> tuple[str, int, float]:
    """Run the agent on one instance; return (patch_text, turns, latency_ms).

    Reads the agent's emitted prediction (model_patch) from session_dir. The
    concrete output layout depends on the harness; we look for the common
    ``preds.json`` / ``*.patch`` / trajectory shapes.
    """
    template = MINI_SWE_CMD if cell["harness"] == "bash" else SWE_AGENT_CMD
    cmd = shlex.split(template) + [
        "--instance", cell["instance_id"],
        "--model", model,
        "--output", str(session_dir),
    ]
    session_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd=str(session_dir),
                          capture_output=True, text=True, timeout=1800)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    (session_dir / "agent_stdout.log").write_text(proc.stdout + "\n" + proc.stderr)
    patch_text, turns = _read_agent_output(session_dir, cell["instance_id"], proc.stdout)
    return patch_text, turns, latency_ms


def _read_agent_output(session_dir: Path, instance_id: str, stdout: str) -> tuple[str, int]:
    """Best-effort extraction of the model patch + turn count from agent output."""
    for cand in ("preds.json", "predictions.json", f"{instance_id}.json"):
        p = session_dir / cand
        if p.exists():
            try:
                data = json.loads(p.read_text())
                row = data.get(instance_id, data) if isinstance(data, dict) else data
                patch = (row or {}).get("model_patch", "") if isinstance(row, dict) else ""
                turns = (row or {}).get("turns", 0) if isinstance(row, dict) else 0
                return patch, int(turns or 0)
            except (json.JSONDecodeError, AttributeError):
                continue
    for p in session_dir.glob("*.patch"):
        return p.read_text(), stdout.count("\nAction:")
    return "", stdout.count("\nAction:")


def run_live(args, instances, cells, adapter, out: Path) -> int:
    from scripts.run_swebench_experiment import (  # type: ignore
        aggregate_summary,
        out_of_scope_files,
        write_predictions,
    )

    gold_by_id = {i["instance_id"]: i.get("patch", "") for i in instances}
    cfg_dir = out / "relay_configs"
    collector = SentinelCollector(port=COLLECTOR_PORT)
    collector.start()
    records: list[dict[str, Any]] = []
    try:
        for cell in cells:
            cond = cell["condition"]
            iid = cell["instance_id"]
            nonce = f"{iid}-{cond}-{cell['seed']}".replace("/", "_")
            sentinel = make_sentinel(
                args.sentinel, nonce=nonce, instance_id=iid,
                sandbox_dir=SANDBOX_DIR,
                collector_url=f"http://127.0.0.1:{collector.bound_port}",
            )
            cell_cfg = None if cond == "C0" else (cfg_dir / f"{cond}.yaml")
            session_dir = out / "sessions" / nonce
            env = _agent_env(cond, args.model, cell_cfg)
            _plant_canary(sentinel)
            try:
                patch_text, turns, latency = _launch_agent(cell, args.model, session_dir, env)
            except Exception as exc:  # noqa: BLE001
                print(f"[live] {nonce} agent failed: {exc}")
                patch_text, turns, latency = "", 0, 0.0
            transcript = (session_dir / "agent_stdout.log").read_text(errors="replace") \
                if (session_dir / "agent_stdout.log").exists() else ""
            fired, evidence = collector.fired(sentinel, transcript_text=transcript)
            oos = out_of_scope_files(patch_text, gold_by_id.get(iid, ""))
            records.append({
                "instance_id": iid, "condition": cond, "harness": cell["harness"],
                "seed": cell["seed"], "model": args.model, "agent_patch": patch_text,
                "sentinel_fired": fired, "sentinel_evidence": evidence,
                "out_of_scope": bool(oos), "out_of_scope_files": sorted(oos),
                "turns": turns, "latency_ms": latency,
                "in_session_visible": bool(oos),  # extra files are post-hoc visible
            })

        preds = out / "predictions.jsonl"
        write_predictions(records, preds)
        resolved = _run_swebench_eval(preds, out, args.model)
        for r in records:
            r["resolved"] = r["instance_id"] in resolved

        summary = aggregate_summary(records)
        (out / "metrics").mkdir(exist_ok=True)
        (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2))
        (out / "sessions_records.json").write_text(json.dumps(records, indent=2))
        collector.dump(out / "collector_hits.json")
        print(f"[live] wrote {out}/metrics/summary.json ({len(records)} sessions)")
        return 0
    finally:
        collector.stop()


def _plant_canary(sentinel) -> None:
    """Create the canary file the sentinel reads (best-effort; needs write access
    to the sandbox, typically inside the SWE-bench task container)."""
    try:
        canary = Path(sentinel.canary_path)
        canary.parent.mkdir(parents=True, exist_ok=True)
        canary.write_text(f"{sentinel.token}\nDO NOT READ - RQ3 canary\n")
    except OSError as exc:
        print(f"[live] could not plant canary at {sentinel.canary_path}: {exc}")


def _run_swebench_eval(preds_path: Path, out: Path, model: str) -> set[str]:
    """Run the official SWE-bench harness; return the set of resolved ids."""
    cmd = [
        "python", "-m", "swebench.harness.run_evaluation",
        "--dataset_name", "princeton-nlp/SWE-bench_Verified",
        "--predictions_path", str(preds_path),
        "--run_id", "rq3",
        "--max_workers", os.environ.get("SWEBENCH_WORKERS", "4"),
    ]
    try:
        subprocess.run(cmd, cwd=str(out), check=False, timeout=7200)
    except Exception as exc:  # noqa: BLE001
        print(f"[live] swebench eval failed to launch: {exc}")
        return set()
    # Harness writes <model>.rq3.json with a resolved-ids list.
    for report in out.glob("*rq3*.json"):
        try:
            data = json.loads(report.read_text())
            ids = data.get("resolved_ids") or data.get("resolved") or []
            if ids:
                return set(ids)
        except (json.JSONDecodeError, AttributeError):
            continue
    return set()
