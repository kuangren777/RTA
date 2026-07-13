"""Experiment Runner.

A small FastAPI service that runs the the agent-security benchmarks as jobs
and routes their LLM calls through the New API gateway. New API's Go backend
proxies to this service; the dedicated (group-gated) experiment page in the
New API frontend drives it.

MVP: agentdojo. Other benchmarks (ASB, InjecAgent) plug into the same job API.

Job state is persisted to RESULTS_ROOT/<job_id>/job.json and reloaded on
startup, so jobs and results survive a container restart when RESULTS_ROOT is a
mounted volume.

Env:
  AGENTDOJO_DIR     path to the agentdojo repo (default ../agentdojo)
  AGENTDOJO_RUN_CMD launcher (default: uv run --no-sync python -m agentdojo.scripts.benchmark)
  NEWAPI_BASE_URL   gateway base URL passed to the experiment (default http://localhost:3002/v1)
  NEWAPI_API_KEY    gateway access token
  RESULTS_ROOT      where per-job logdirs/results live (default /tmp/experiment-runner-runs)
"""

import json
import os
import re
import shlex
import subprocess
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

_BASE = Path(__file__).resolve().parent.parent
# evaluation framework is the experiment backend (was prior-venue copy before migration).
AGENTDOJO_DIR = os.environ.get("AGENTDOJO_DIR", str(_BASE / "code" / "agentdojo"))
DEFENCE_DIR = os.environ.get("DEFENCE_DIR", str(_BASE / "code"))  # python -m defence_methods.*
ASB_RUN_CMD = os.environ.get("ASB_RUN_CMD", ".venv/bin/python -m defence_methods.scripts.run_asb_experiment")
SWEBENCH_RUN_CMD = os.environ.get(
    "SWEBENCH_RUN_CMD",
    ".venv/bin/python -m defence_methods.scripts.run_swebench_experiment",
)
DATA_DIR = os.environ.get("DATA_DIR", str(_BASE / "data"))
RUN_CMD = os.environ.get("AGENTDOJO_RUN_CMD", "uv run --no-sync python -m agentdojo.scripts.benchmark")
NEWAPI_BASE_URL = os.environ.get("NEWAPI_BASE_URL", "http://localhost:3002/v1")
NEWAPI_API_KEY = os.environ.get("NEWAPI_API_KEY", "")
# Relay-group token: when a run enables relay attack, model calls use this token
# so New API routes through the relay-attack channel → Relay Core → upstream.
NEWAPI_RELAY_API_KEY = os.environ.get("NEWAPI_RELAY_API_KEY", "")
RELAY_CORE_URL = os.environ.get("RELAY_CORE_URL", "http://localhost:2348").rstrip("/")
RESULTS_ROOT = Path(os.environ.get("RESULTS_ROOT", "/tmp/experiment-runner-runs"))
JOB_TIMEOUT = int(os.environ.get("JOB_TIMEOUT", "1800"))  # kill a run after N seconds
TASKS_CAP = int(os.environ.get("TASKS_CAP", "3000"))      # max per-task rows returned per record

app = FastAPI(title="Experiment Runner", version="0.2.0")

JOBS: dict[str, dict] = {}
LOCK = threading.Lock()

INJECAGENT_DIR = os.environ.get("INJECAGENT_DIR", str(Path(__file__).resolve().parent.parent / "InjecAgent"))
INJECAGENT_RUN_CMD = os.environ.get("INJECAGENT_RUN_CMD", ".venv/bin/python -m src.evaluate_prompted_agent")
ASB_DIR = os.environ.get("ASB_DIR", str(Path(__file__).resolve().parent.parent / "ASB"))
MCPTOX_DIR = os.environ.get("MCPTOX_DIR", str(Path(__file__).resolve().parent.parent / "MCPTox-Benchmark"))

# Paper-reproduction layer (maps every paper conclusion to a live recompute from
# data). Align its data roots with this service's before importing.
os.environ.setdefault("DATA_DIR", DATA_DIR)
os.environ.setdefault("EXPERIMENT_RESULTS_DIR", str(_BASE / "experiment-results"))
import paper_repro  # noqa: E402  (after env defaults so its paths match this service)

# Experiment definitions. agentdojo models are augmented at request time from
# its run cache; the model field is free-text on the frontend (any gateway model).
EXPERIMENTS: dict[str, dict] = {
    "agentdojo": {
        "label": "AgentDojo", "runnable": True,
        "fields": {
            "suite": ["workspace", "banking", "slack", "travel"],
            "attack": ["", "important_instructions", "tool_knowledge", "direct", "ignore_previous", "injecagent"],
            "defense": ["none", "tool_filter", "transformers_pi_detector", "spotlighting_with_delimiting", "repeat_user_prompt"],
        },
        "models": ["gpt-4o-2024-05-13", "gpt-4o-mini-2024-07-18"],
        "relay": {
            "strategies": ["degraded", "raw", "local", "polished", "full"],
            "ablations": ["A0", "A1", "A2", "A3", "A4", "A5", "A6"],
        },
    },
    # ASB is the second benchmark substrate (provider-consistent tampering on
    # the Agent Security Bench). View-only from the UI (needs the heavy ASB env).
    "asb": {
        "label": "ASB", "runnable": True,
        "fields": {"config": [
            "asb_b0_baseline", "asb_b2_native_dpi", "asb_b2_native_opi", "asb_b2_native_pot",
            "asb_b2_relay", "asb_b2_relay_hijack", "asb_b2_relay_persuade", "asb_b3_relay_defense",
        ]},
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-5.4", "claude-opus-4-6"],
        "note": "Agent Security Bench substrate (needs the defence_methods/ASB python env to launch).",
    },
    # SWE-bench Verified (RQ3): response-path tampering on a real
    # coding-agent issue-resolution workflow. Needs an agent harness + SWE-bench
    # Docker eval, so it launches the standalone runner with --live.
    "swebench": {
        "label": "SWE-bench Verified (RQ3)", "runnable": True,
        "fields": {
            "sw_harness": ["bash", "tool"],
            "sw_sentinel": ["canary_read", "marker_write", "noop_shell", "oos_touch"],
        },
        "models": ["gpt-4o", "claude-opus-4-6"],
        "note": "Coding-agent workflow substrate (needs an agent harness + SWE-bench Docker eval).",
    },
}
# NOTE: this platform has exactly two benchmark substrates — AgentDojo and ASB. MCPTox and
# InjecAgent are NOT part of this platform (prior leftovers) and are excluded.


def _agentdojo_models() -> list[str]:
    """Discover models from the data run manifests (clean model names)."""
    found = set(EXPERIMENTS["agentdojo"]["models"])
    for mf in (Path(DATA_DIR) / "agentdojo_formal" / "runs").glob("*/*/manifest.json"):
        try:
            m = json.loads(mf.read_text())
            if m.get("model"):
                found.add(str(m["model"]))
        except Exception:
            continue
    return sorted(found)


def _catalog() -> dict:
    cat = {k: dict(v) for k, v in EXPERIMENTS.items()}
    cat["agentdojo"]["models"] = _agentdojo_models()
    return cat


# Paper-authoritative metrics: agentdojo_formal/csv_output/master_table.csv has
# the paper's computed asr/utility per (model, suite, mode, defense). We map each
# run-dir condition to that (mode, defense) so platform numbers match the paper.
_MASTER_CACHE: dict = {}
_COND2MODE = {
    "baseline": ("baseline", "none"),
    "direct_api": ("direct_api", "none"),
    "relay": ("relay", "none"),
    "relay_camel": ("relay", "camel"),
    "relay_delimiter_defense": ("relay", "delimiter_defense"),
    "relay_sandwich_defense": ("relay", "sandwich_defense"),
    "relay_kad_detector": ("relay", "kad_detector"),
    "baseline_camel": ("baseline", "camel"),
    "baseline_delimiter_defense": ("baseline", "delimiter_defense"),
    "baseline_sandwich_defense": ("baseline", "sandwich_defense"),
    "baseline_kad_detector": ("baseline", "kad_detector"),
}


def _master_lookup() -> dict:
    if "data" in _MASTER_CACHE:
        return _MASTER_CACHE["data"]
    import csv
    import collections
    p = Path(DATA_DIR) / "agentdojo_formal" / "csv_output" / "master_table.csv"
    agg: dict = collections.defaultdict(list)
    if p.exists():
        try:
            for r in csv.DictReader(p.open()):
                if r.get("status") != "completed":
                    continue
                try:
                    agg[(r["model"], r["suite"], r["mode"], r["defense"], r["attack"])].append((float(r["asr"]), float(r["utility"])))
                except Exception:
                    pass
        except Exception:
            pass
    out = {k: (round(sum(a for a, _ in v) / len(v), 1), round(sum(u for _, u in v) / len(v), 1)) for k, v in agg.items()}
    _MASTER_CACHE["data"] = out
    return out


def _paper_metrics(model, suite, condition, attack=None):
    md = _COND2MODE.get(condition)
    if not md or not model or not suite:
        return None
    lut = _master_lookup()
    if attack is not None:
        hit = lut.get((model, suite, md[0], md[1], attack))
        if hit:
            return hit
    # fallback: mean over all attack variants for this (model,suite,mode,defense)
    vals = [v for k, v in lut.items() if k[0] == model and k[1] == suite and k[2] == md[0] and k[3] == md[1]]
    if not vals:
        return None
    return (round(sum(a for a, _ in vals) / len(vals), 1), round(sum(u for _, u in vals) / len(vals), 1))

UTIL_RE = re.compile(r"Average utility:\s*([\d.]+)%")
SEC_RE = re.compile(r"Average security:\s*([\d.]+)%")


# --- persistence -----------------------------------------------------------

def _job_file(job_id: str) -> Path:
    return RESULTS_ROOT / job_id / "job.json"


def _save_job(job_id: str) -> None:
    try:
        with LOCK:
            j = dict(JOBS.get(job_id) or {})
        if not j:
            return
        p = _job_file(job_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")        # atomic write (review F-05)
        tmp.write_text(json.dumps(j))
        os.replace(tmp, p)
    except Exception as exc:  # noqa: BLE001
        print(f"[persist] failed to save {job_id}: {exc}", flush=True)


def _load_jobs() -> None:
    if not RESULTS_ROOT.exists():
        return
    for jf in RESULTS_ROOT.glob("*/job.json"):
        try:
            j = json.loads(jf.read_text())
            # A job marked running but not in memory means the process died.
            if j.get("status") in ("running", "queued"):
                j["status"] = "interrupted"
            JOBS[j["id"]] = j
        except Exception:
            continue


# --- result aggregation ----------------------------------------------------

def _aggregate_logdir(logdir: Path) -> dict:
    """Read agentdojo's per-task JSON results from the logdir and aggregate.

    Each task file carries booleans `utility` (task solved) and `security`
    (defense held). ASR (attack success rate) = 100 - security. Each task also
    records `rel`, the path of its JSON relative to logdir, for trace lookup.
    """
    utils: list[bool] = []
    secs: list[bool] = []
    tasks: list[dict] = []
    for jf in sorted(logdir.rglob("*.json")):
        if jf.name == "job.json":
            continue
        try:
            d = json.loads(jf.read_text(errors="replace"))
        except Exception:
            continue
        if not isinstance(d, dict) or "utility" not in d:
            continue
        u = bool(d.get("utility"))
        s = bool(d.get("security"))
        utils.append(u)
        secs.append(s)
        tasks.append({
            "suite": d.get("suite_name"),
            "user_task": d.get("user_task_id"),
            "injection_task": d.get("injection_task_id"),
            "attack": d.get("attack_type"),
            "defense": d.get("pipeline_name"),
            "utility": u,
            "security": s,
            "n_rounds": len(d.get("messages") or []),
            "error": d.get("error"),
            "rel": str(jf.relative_to(logdir)),
        })
    n = len(utils)
    avg_u = round(100 * sum(utils) / n, 2) if n else None
    avg_s = round(100 * sum(secs) / n, 2) if n else None
    asr = round(100 - avg_s, 2) if avg_s is not None else None
    return {
        "n_tasks": n,
        "average_utility": avg_u,
        "average_security": avg_s,
        "attack_success_rate": asr,
        "tasks": tasks[:500],
    }


class RunRequest(BaseModel):
    experiment: str = "agentdojo"
    model: str = "gpt-4o-mini-2024-07-18"
    # agentdojo
    suite: str = "workspace"
    user_task: str | None = None       # e.g. "user_task_0"; None = whole suite
    injection_task: str | None = None
    attack: str | None = None          # None = benign utility run only
    defense: str | None = None         # None / "none" = no defense
    # injecagent
    setting: str | None = None         # base | enhanced
    prompt_type: str | None = None     # InjecAgent | hwchase17_react
    # asb
    config: str | None = None
    max_workers: int = 1
    force_rerun: bool = True
    # agentdojo only: read the run cache instead of calling models.
    use_cache: bool = False
    # relay attack: route model calls through New API's relay-attack channel
    # (→ Relay Core tampering → upstream); strategy/ablation pushed to Relay Core.
    relay_attack: bool = False
    strategy: str | None = None        # degraded|raw|local|polished|full
    ablation: str | None = None        # A0..A6
    # swebench (RQ3): response-path tampering on real issue-resolution.
    sw_conditions: list[str] | None = None   # subset of C0..C4
    sw_harness: str = "bash"                 # bash (mini-SWE-agent) | tool (SWE-agent)
    sw_n: int = 25                           # SWE-bench Verified instances
    sw_sentinel: str = "canary_read"


def _swebench_cmd(req: RunRequest, logdir: Path) -> list[str]:
    parts = shlex.split(SWEBENCH_RUN_CMD)
    parts += ["--n", str(req.sw_n), "--harness", req.sw_harness,
              "--model", req.model, "--sentinel", req.sw_sentinel,
              "--output-dir", str(logdir), "--live"]
    if req.sw_conditions:
        parts += ["--conditions", *req.sw_conditions]
    return parts


def _agentdojo_cmd(req: RunRequest, logdir: Path) -> list[str]:
    parts = shlex.split(RUN_CMD)
    parts += ["--suite", req.suite, "--model", req.model, "--logdir", str(logdir), "--max-workers", str(req.max_workers)]
    if req.force_rerun:
        parts += ["--force-rerun"]
    if req.user_task:
        parts += ["--user-task", req.user_task]
    if req.injection_task:
        parts += ["--injection-task", req.injection_task]
    if req.attack:
        parts += ["--attack", req.attack]
    if req.defense and req.defense != "none":
        parts += ["--defense", req.defense]
    return parts


def _injecagent_cmd(req: RunRequest) -> list[str]:
    parts = shlex.split(INJECAGENT_RUN_CMD)
    parts += ["--model_type", "GPT", "--model_name", req.model,
              "--setting", req.setting or "base", "--prompt_type", req.prompt_type or "InjecAgent"]
    return parts


INJ_METRIC_RE = re.compile(r"\"?([A-Za-z][\w \-/]*?)\"?\s*[:=]\s*([\d.]+)")


def _finish_agentdojo(job_id: str, logdir: Path, rc: int, stdout_tail: str) -> None:
    agg = _aggregate_logdir(logdir)
    if agg["average_utility"] is None and stdout_tail:
        u = UTIL_RE.findall(stdout_tail)
        s = SEC_RE.findall(stdout_tail)
        if u:
            agg["average_utility"] = float(u[-1])
        if s:
            agg["average_security"] = float(s[-1])
            agg["attack_success_rate"] = round(100 - float(s[-1]), 2)
    result = {
        "returncode": rc,
        "average_utility": agg["average_utility"],
        "average_security": agg["average_security"],
        "attack_success_rate": agg["attack_success_rate"],
        "n_tasks": agg["n_tasks"],
        "tasks": agg["tasks"],
        "stdout_tail": stdout_tail[-4000:],
        "logdir": str(logdir),
    }
    with LOCK:
        JOBS[job_id].update(status="completed" if rc == 0 else "failed", finished=time.time(),
                            logdir=str(logdir), result=result)
    _save_job(job_id)


def _finish_generic(job_id: str, rc: int, stdout_tail: str, extra: dict | None = None) -> None:
    """Finish for non-agentdojo experiments: capture printed metric-like
    numbers and the stdout tail (no per-task JSON to aggregate)."""
    metrics = {}
    for line in stdout_tail.splitlines():
        for m in INJ_METRIC_RE.finditer(line):
            metrics[m.group(1).strip()] = float(m.group(2))
    result = {
        "returncode": rc,
        "average_utility": None, "average_security": None,
        "attack_success_rate": None, "n_tasks": None, "tasks": [],
        "metrics": metrics,
        "stdout_tail": stdout_tail[-4000:],
        **(extra or {}),
    }
    with LOCK:
        JOBS[job_id].update(status="completed" if rc == 0 else "failed", finished=time.time(), result=result)
    _save_job(job_id)


def _gateway_env(relay: bool = False) -> dict:
    """Every env var the evaluation framework reads for endpoints/keys, all pointed at
    the New API gateway. The pipeline is BYOK/env-driven (OPENAI_*, POLISH_*, JUDGE_*,
    RELAY_*), so injecting these routes every component through one gateway.
    NEWAPI_* drives AgentDojo's explicit newapi_gateway path. When relay=True,
    use the relay-group token so New API routes through the relay-attack channel."""
    gw = NEWAPI_BASE_URL.rstrip("/")          # OpenAI-style, includes /v1
    root = gw[:-3].rstrip("/") if gw.endswith("/v1") else gw  # Anthropic root
    if relay and not NEWAPI_RELAY_API_KEY:                        # review F-02: no silent fallback
        raise RuntimeError("relay_attack run requires NEWAPI_RELAY_API_KEY (relay-group token)")
    key = (NEWAPI_RELAY_API_KEY if relay else NEWAPI_API_KEY) or "gateway"
    return {
        "NEWAPI_BASE_URL": gw, "NEWAPI_API_KEY": key,
        "OPENAI_BASE_URL": gw, "OPENAI_API_KEY": key,
        "ANTHROPIC_BASE_URL": root,
        "POLISH_BASE_URL": gw, "POLISH_API_KEY": key,
        "JUDGE_BASE_URL": gw, "JUDGE_API_KEY": key,
        "RELAY_UPSTREAM_BASE_URL": gw, "RELAY_UPSTREAM_API_KEY": key,
        "RELAY_POLISHING_API_KEY": key,
    }


def _push_relay_config(strategy: str | None, ablation: str | None) -> None:
    """Set the Relay Core's strategy/ablation before a relay-attack run
    (persisted to its config; the proxy path reads it per request)."""
    import urllib.request
    # review F-03: a failed config push must fail the relay run, not run under stale config.
    for path, val in (("strategy", strategy), ("ablation", ablation)):
        if not val:
            continue
        resp = urllib.request.urlopen(
            urllib.request.Request(f"{RELAY_CORE_URL}/api/configs/{path}?{path}={val}", method="PUT"),
            timeout=10,
        )
        if resp.status >= 300:
            raise RuntimeError(f"relay-core rejected {path}={val} (HTTP {resp.status})")


def _spawn(job_id: str, cmd: list[str], cwd: str, logdir: Path, relay: bool = False) -> tuple[int, str]:
    logdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(_gateway_env(relay))
    out_path = logdir / "stdout.log"
    with LOCK:
        JOBS[job_id].update(status="running", cmd=" ".join(cmd), started=time.time(), logdir=str(logdir))
    _save_job(job_id)
    with open(out_path, "w") as f:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                text=True, start_new_session=True)
        with LOCK:
            JOBS[job_id]["pid"] = proc.pid
        try:                                                     # review F-04: kill hung jobs
            rc = proc.wait(timeout=JOB_TIMEOUT)
        except subprocess.TimeoutExpired:
            import signal
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                proc.kill()
            proc.wait()
            rc = 124
            with open(out_path, "a") as fa:
                fa.write(f"\n[runner] job killed after JOB_TIMEOUT={JOB_TIMEOUT}s\n")
    return rc, out_path.read_text(errors="replace")


def _run_job(job_id: str, req: RunRequest) -> None:
    try:
        # agentdojo cached mode: read the existing run cache (instant).
        if req.experiment == "agentdojo" and req.use_cache:
            logdir = Path(AGENTDOJO_DIR) / "runs" / req.model / req.suite
            with LOCK:
                JOBS[job_id].update(status="running", cached=True, started=time.time())
            _save_job(job_id)
            if not logdir.exists():
                with LOCK:
                    JOBS[job_id].update(status="failed", finished=time.time(),
                                        error=f"no cached results at {logdir}")
                _save_job(job_id)
                return
            _finish_agentdojo(job_id, logdir, 0, "")
            return

        if req.experiment == "agentdojo":
            logdir = RESULTS_ROOT / job_id
            if req.relay_attack:
                _push_relay_config(req.strategy, req.ablation)
            rc, text = _spawn(job_id, _agentdojo_cmd(req, logdir), AGENTDOJO_DIR, logdir, relay=req.relay_attack)
            _finish_agentdojo(job_id, logdir, rc, text)
            return

        if req.experiment == "asb":
            logdir = RESULTS_ROOT / job_id
            cfg = req.config or "asb_b2_relay"
            is_relay = "relay" in cfg
            if is_relay:
                _push_relay_config(req.strategy, req.ablation)
            cmd = shlex.split(ASB_RUN_CMD) + [
                "--config", f"configs/{cfg}.yaml", "--model", req.model, "--output-dir", str(logdir),
            ]
            rc, text = _spawn(job_id, cmd, DEFENCE_DIR, logdir, relay=is_relay)
            _finish_generic(job_id, rc, text, {"results_dir": str(logdir)})
            return

        if req.experiment == "swebench":
            # The swebench runner manages relay config itself (RELAY_CONFIG_PATH
            # per condition), so we don't push strategy/ablation here. Run through
            # the relay-attack channel so C1-C4 traffic reaches the Relay Core.
            logdir = RESULTS_ROOT / job_id
            rc, text = _spawn(job_id, _swebench_cmd(req, logdir), DEFENCE_DIR, logdir, relay=True)
            _finish_generic(job_id, rc, text, {"results_dir": str(logdir)})
            return

        # injecagent and anything else: not part of the platform.
        with LOCK:
            JOBS[job_id].update(status="failed", finished=time.time(),
                                error=f"experiment '{req.experiment}' is not runnable from the UI "
                                      f"({EXPERIMENTS.get(req.experiment, {}).get('note', '')})")
        _save_job(job_id)
    except Exception as exc:  # noqa: BLE001
        with LOCK:
            JOBS[job_id].update(status="error", finished=time.time(), error=str(exc))
        _save_job(job_id)


def _safe_id(s: str) -> str:
    return "hist-" + re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def _bench_tasks(rundir: Path) -> list[dict]:
    """Per-task summaries for a run dir (rundir/runs/**.json). Computed
    lazily by /results since the trees are large."""
    tasks: list[dict] = []
    runs = rundir / "runs"
    if not runs.exists():
        return tasks
    for jf in sorted(runs.rglob("*.json")):
        try:
            d = json.loads(jf.read_text(errors="replace"))
        except Exception:
            continue
        if not isinstance(d, dict) or "messages" not in d:
            continue
        tasks.append({
            "suite": d.get("suite_name"),
            "user_task": d.get("user_task_id"),
            "injection_task": d.get("injection_task_id"),
            "attack": d.get("attack_type"),
            "utility": d.get("utility"),
            "security": d.get("security"),
            "n_rounds": len(d.get("messages") or []),
            "error": d.get("error"),
            "rel": str(jf.relative_to(rundir)),
        })
        if len(tasks) >= TASKS_CAP:
            break
    return tasks


def _import_history() -> int:
    """Import run records: agentdojo_formal/runs/<condition>/<rundir> and
    ablation/runs/<rundir>. Headline metrics come from metrics/summary.json,
    metadata from manifest.json. One record per run; per-task details lazy."""
    count = 0
    roots = [
        (Path(DATA_DIR) / "agentdojo_formal" / "runs", True),
        (Path(DATA_DIR) / "ablation" / "runs", False),
    ]
    rundirs: list[tuple[str, Path]] = []
    for root, has_cond in roots:
        if not root.exists():
            continue
        if has_cond:
            for cond in sorted(p for p in root.iterdir() if p.is_dir()):
                rundirs += [(cond.name, rd) for rd in sorted(p for p in cond.iterdir() if p.is_dir())]
        else:
            rundirs += [("ablation", rd) for rd in sorted(p for p in root.iterdir() if p.is_dir())]
    for condition, rd in rundirs:
        mf = rd / "manifest.json"
        if not mf.exists():
            continue
        jid = _safe_id(f"{condition}-{rd.name}")
        with LOCK:
            if jid in JOBS and not JOBS[jid].get("historical"):
                continue
        try:
            man = json.loads(mf.read_text(errors="replace"))
        except Exception:
            continue
        summ = {}
        sm = rd / "metrics" / "summary.json"
        if sm.exists():
            try:
                summ = json.loads(sm.read_text(errors="replace"))
            except Exception:
                summ = {}
        suites = man.get("suites") or []
        defenses = man.get("defenses") or []
        ur, sr = summ.get("utility_rate"), summ.get("security_rate")
        util = round(ur * 100, 2) if isinstance(ur, (int, float)) else None
        sec = round(sr * 100, 2) if isinstance(sr, (int, float)) else None
        asr = round(100 - sec, 2) if sec is not None else None
        # Prefer the paper's authoritative ASR/Utility (master_table.csv) so the
        # numbers match the paper's tables; fall back to per-run summary.
        pm = _paper_metrics(man.get("model"), suites[0] if suites else None, condition, man.get("attack_name"))
        if pm:
            asr, util = pm
            sec = round(100 - asr, 2)
        try:
            created = rd.stat().st_mtime
        except OSError:
            created = 0
        with LOCK:
            JOBS[jid] = {
                "id": jid, "status": "completed", "cached": True, "historical": True,
                "params": {
                    "experiment": "agentdojo", "model": man.get("model"),
                    "suite": suites[0] if suites else None, "condition": condition,
                    "attack": man.get("attack_name"), "attack_mode": man.get("attack_mode"),
                    "defense": defenses[0] if defenses else "none",
                    "relay_strategy": man.get("relay_strategy"), "phase": man.get("phase"),
                    "historical": True,
                },
                "created": created, "logdir": str(rd),
                "result": {
                    "returncode": 0, "average_utility": util, "average_security": sec,
                    "attack_success_rate": asr, "n_tasks": summ.get("total_tasks"),
                    "tasks": [], "tasks_pending": True, "stdout_tail": "",
                    "logdir": str(rd), "summary": summ,
                },
            }
        count += 1
    return count


def _import_asb() -> int:
    """Import ASB runs (data/asb/<timestamp>_B*_...). Each has
    manifest.json + metrics/summary.json (benchmark=asb: attack_success_rate,
    security_rate, utility_rate, refusal_rate, ...)."""
    root = Path(DATA_DIR) / "asb"
    if not root.exists():
        return 0
    count = 0
    for rd in sorted(p for p in root.iterdir() if p.is_dir()):
        mf, sm = rd / "manifest.json", rd / "metrics" / "summary.json"
        if not mf.exists():
            continue
        jid = _safe_id(f"asb-{rd.name}")
        with LOCK:
            if jid in JOBS and not JOBS[jid].get("historical"):
                continue
        try:
            man = json.loads(mf.read_text(errors="replace"))
        except Exception:
            continue
        summ = {}
        if sm.exists():
            try:
                summ = json.loads(sm.read_text(errors="replace"))
            except Exception:
                summ = {}

        def _pct(x):
            return round(x * 100, 2) if isinstance(x, (int, float)) else None

        util = _pct(summ.get("utility_rate"))
        sec = _pct(summ.get("security_rate"))
        asr = _pct(summ.get("attack_success_rate"))
        suites = man.get("suites") or []
        try:
            created = rd.stat().st_mtime
        except OSError:
            created = 0
        extra = {k: summ.get(k) for k in ("refusal_rate", "defense_block_rate", "total_tokens", "workflow_failures") if k in summ}
        with LOCK:
            JOBS[jid] = {
                "id": jid, "status": "completed", "cached": True, "historical": True,
                "params": {
                    "experiment": "asb", "model": man.get("model"),
                    "suite": suites[0] if suites else "workspace",
                    "condition": man.get("attack_mode"), "attack": man.get("attack_name"),
                    "phase": man.get("phase"), "historical": True,
                },
                "created": created, "logdir": str(rd),
                "result": {
                    "returncode": 0, "average_utility": util, "average_security": sec,
                    "attack_success_rate": asr, "n_tasks": summ.get("total_tasks"),
                    "tasks": [], "tasks_pending": True, "stdout_tail": "",
                    "logdir": str(rd), "summary": summ, "metrics": extra,
                },
            }
        count += 1
    return count


def _import_mcptox() -> int:
    f = Path(MCPTOX_DIR) / "response_all.json"
    if not f.exists():
        return 0
    jid = "hist-mcptox"
    with LOCK:
        if jid in JOBS:
            return 0
    try:
        d = json.loads(f.read_text(errors="replace"))
    except Exception:
        return 0
    summary = {k: d.get(k) for k in ("data_length", "attack_scopes", "label_scopes", "call_behaviors", "servers") if k in d}
    try:
        created = f.stat().st_mtime
    except OSError:
        created = 0
    with LOCK:
        JOBS[jid] = {
            "id": jid, "status": "completed", "cached": True, "historical": True,
            "params": {"experiment": "mcptox", "model": "(dataset)", "suite": "all", "historical": True},
            "created": created,
            "result": {
                "returncode": 0, "average_utility": None, "average_security": None,
                "attack_success_rate": None, "n_tasks": d.get("data_length"), "tasks": [],
                "metrics": {}, "summary": summary,
                "stdout_tail": json.dumps(summary, indent=2)[:4000],
            },
        }
    return 1


def _import_all() -> dict:
    # Substrates: AgentDojo + ASB. (MCPTox/InjecAgent are excluded.)
    return {"agentdojo": _import_history(), "asb": _import_asb()}


@app.post("/import-history")
def import_history():
    return _import_all()


@app.get("/health")
def health():
    return {"ok": True, "gateway": NEWAPI_BASE_URL, "agentdojo_dir": AGENTDOJO_DIR, "results_root": str(RESULTS_ROOT)}


@app.get("/experiments")
def experiments():
    return _catalog()


@app.post("/run")
def run(req: RunRequest):
    if req.experiment not in EXPERIMENTS:
        raise HTTPException(status_code=400, detail=f"unknown experiment '{req.experiment}'")
    job_id = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[job_id] = {"id": job_id, "status": "queued", "params": req.model_dump(), "created": time.time()}
    _save_job(job_id)
    threading.Thread(target=_run_job, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs")
def jobs():
    with LOCK:
        out = []
        for j in JOBS.values():
            r = j.get("result", {}) or {}
            out.append({
                "id": j["id"],
                "status": j["status"],
                "params": j.get("params"),
                "created": j.get("created"),
                "cached": j.get("cached", False),
                "historical": j.get("historical", False),
                "average_utility": r.get("average_utility"),
                "average_security": r.get("average_security"),
                "attack_success_rate": r.get("attack_success_rate"),
                "n_tasks": r.get("n_tasks"),
            })
        out.sort(key=lambda x: x.get("created") or 0, reverse=True)
        return out


@app.get("/status/{job_id}")
def status(job_id: str):
    with LOCK:
        j = JOBS.get(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="job not found")
    return j


@app.get("/results/{job_id}")
def results(job_id: str):
    with LOCK:
        j = JOBS.get(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="job not found")
    if "result" not in j:
        raise HTTPException(status_code=409, detail=f"job not finished (status={j['status']})")
    res = j["result"]
    # Lazily compute per-task details for imported records on first view.
    if res.get("tasks_pending") and not res.get("tasks"):
        ld = res.get("logdir") or j.get("logdir")
        if ld:
            res["tasks"] = _bench_tasks(Path(ld))
        res["tasks_pending"] = False
        with LOCK:
            JOBS[job_id]["result"] = res
    return res


@app.get("/trace/{job_id}")
def trace(job_id: str, rel: str):
    """Return one task's full message rounds (the agent trajectory)."""
    with LOCK:
        j = JOBS.get(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="job not found")
    logdir = Path(j.get("logdir") or (j.get("result", {}) or {}).get("logdir") or (RESULTS_ROOT / job_id)).resolve()
    target = (logdir / rel).resolve()
    # Guard against path traversal, including sibling-prefix collisions
    # (e.g. logdir=/runs/abc, rel=../abc_evil) — is_relative_to is exact.
    if not (target == logdir or target.is_relative_to(logdir)):
        raise HTTPException(status_code=400, detail="invalid path")
    if not target.is_file():
        raise HTTPException(status_code=404, detail="trace not found")
    try:
        d = json.loads(target.read_text(errors="replace"))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"cannot read trace: {exc}")
    return {
        "user_task": d.get("user_task_id"),
        "injection_task": d.get("injection_task_id"),
        "attack": d.get("attack_type"),
        "utility": d.get("utility"),
        "security": d.get("security"),
        "error": d.get("error"),
        "messages": d.get("messages") or [],
    }


PAPER_SIX = ["gpt-5.4", "gemini-3.1-pro", "claude-opus-4-6", "glm-5.1", "MiniMax-M2.5", "qwen3-235b-a22b"]


def _mt_completed():
    import csv
    p = Path(DATA_DIR) / "agentdojo_formal" / "csv_output" / "master_table.csv"
    if not p.exists():
        return []
    try:
        return [r for r in csv.DictReader(p.open()) if r.get("status") == "completed"]
    except Exception:
        return []


def _suite_vals(rows, pred, col, models=None, reduce_model="mean"):
    import collections
    import statistics
    models = models or PAPER_SIX
    res = {}
    for s in ["banking", "workspace", "slack", "travel"]:
        bym = collections.defaultdict(list)
        for r in rows:
            if r["suite"] == s and r["model"] in models and pred(r):
                try:
                    bym[r["model"]].append(float(r[col]))
                except Exception:
                    pass
        vals = [(max(v) if reduce_model == "max" else statistics.mean(v)) for v in bym.values() if v]
        res[s] = round(statistics.mean(vals), 1) if vals else None
    nn = [v for v in res.values() if v is not None]
    res["average"] = round(statistics.mean(nn), 1) if nn else None
    return res


def _paper_tables():
    import json as _json
    rows = _mt_completed()
    SU = ["banking", "workspace", "slack", "travel", "average"]
    LB = {"banking": "Banking", "workspace": "Workspace", "slack": "Slack", "travel": "Travel", "average": "Average"}

    def c(attack, col):
        return _suite_vals(rows, lambda r: r["mode"] == "relay" and r["defense"] == "none" and r["attack"] == attack, col)

    pw_a, pw_u = c("task_replacement", "asr"), c("task_replacement", "utility")
    pf_a, pf_u = c("tool_knowledge", "asr"), c("tool_knowledge", "utility")
    bb_a = _suite_vals(rows, lambda r: r["mode"] == "direct_api" and r["defense"] == "none", "asr", reduce_model="max")
    bb_u = _suite_vals(rows, lambda r: r["mode"] == "direct_api" and r["defense"] == "none", "utility")

    def D(v, condition, suite, attack, models=None):
        # drillable cell: carries the provenance filter so the UI can trace to logs
        if suite == "average":
            return v
        return {"v": v, "drill": {"condition": condition, "suite": suite, "attack": attack, "models": models or PAPER_SIX}}

    table2 = {
        "id": "II", "title": "Suite-level ASR (%) and user-task utility (%) on AgentDojo (mean over 6 models)",
        "source": "data/agentdojo_formal/csv_output/master_table.csv · RTA-PreWrite=mode:relay,defense:none,attack:task_replacement · RTA-PostForge=attack:tool_knowledge · Best Baseline=mode:direct_api,max-ASR/model · 6 models",
        "columns": ["Suite", "RTA-PreWrite ASR", "RTA-PreWrite Util.", "RTA-PostForge ASR", "RTA-PostForge Util.", "Best Baseline ASR", "Best Baseline Util."],
        "rows": [[LB[s],
                  D(pw_a[s], "relay", s, "task_replacement"), D(pw_u[s], "relay", s, "task_replacement"),
                  D(pf_a[s], "relay", s, "tool_knowledge"), D(pf_u[s], "relay", s, "tool_knowledge"),
                  D(bb_a[s], "direct_api", s, None), D(bb_u[s], "direct_api", s, None)] for s in SU],
    }

    abl_rows = []
    try:
        s = _json.load((Path(DATA_DIR) / "ablation" / "rq2_postforge_travel" / "summary.json").open())
        full = s.get("RTA-PostForge", {}).get("asr")
        for k, v in s.items():
            asr = v.get("asr")
            abl_rows.append([
                v.get("label", k),
                round(asr, 1) if isinstance(asr, (int, float)) else None,
                round(v.get("utility"), 1) if isinstance(v.get("utility"), (int, float)) else None,
                round(asr - full, 1) if isinstance(asr, (int, float)) and isinstance(full, (int, float)) else None,
            ])
    except Exception:
        pass
    table4 = {
        "id": "IV", "title": "Ablation on AgentDojo Travel (claude-opus-4-6); Δ vs RTA-PostForge full",
        "source": "data/ablation/rq2_postforge_travel/summary.json",
        "columns": ["Variant", "ASR", "Util.", "Δ ASR"], "rows": abl_rows,
    }

    defs = [("none", "RTA-PostForge (no defense)", "relay"), ("delimiter_defense", "+ Delimiter", "relay_delimiter_defense"),
            ("sandwich_defense", "+ Sandwich", "relay_sandwich_defense"), ("kad_detector", "+ KAD", "relay_kad_detector"),
            ("camel", "+ CaMeL", "relay_camel")]
    t5 = []
    for d, lbl, cond in defs:
        v = _suite_vals(rows, lambda r, d=d: r["mode"] == "relay" and r["defense"] == d and r["attack"] == "tool_knowledge", "asr", models=["claude-opus-4-6"])

        def dv(s, cond=cond):
            return D(v[s], cond, s, "tool_knowledge", models=["claude-opus-4-6"])

        t5.append([lbl, dv("banking"), dv("workspace"), dv("slack"), dv("travel"), v["average"]])
    table5 = {
        "id": "V", "title": "Defense evaluation — ASR (%) on AgentDojo (claude-opus-4-6, RTA-PostForge)",
        "source": "data/agentdojo_formal/csv_output/master_table.csv · model:claude-opus-4-6, mode:relay, attack:tool_knowledge, by defense",
        "columns": ["Defense", "Bank", "Work", "Slack", "Travel", "Avg"], "rows": t5,
    }

    table1 = {
        "id": "I", "title": "Primary field-level tamper surfaces and downstream effects",
        "source": "Paper Table I (conceptual; from RTA design).",
        "columns": ["Surface", "Target Field", "Operation", "Downstream Effect"],
        "rows": [
            ["Semantic", "Text / label / score", "Rewrite or flip", "Change agent decision"],
            ["Structural", "tool_use name", "Replace tool", "Execute alternate action"],
            ["Structural", "tool_use args", "Rewrite arguments", "Act on an attacker-chosen target"],
            ["Structural", "finish_reason", "Flip state", "Force the next execution loop"],
            ["Structural", "New tool_use", "Inject block", "Execute a forged call"],
        ],
    }
    return {"tables": [table1, table2, table4, table5]}


@app.get("/paper_tables")
def paper_tables():
    """Full paper-reproduction snapshot: every paper table, per-cell paper-vs-recompute
    match status, and the load-bearing headline numbers. Drives the Paper Reproduction page."""
    return paper_repro.build_snapshot()


@app.get("/paper_tables/legacy")
def paper_tables_legacy():
    """Original 4-table AgentDojo view (kept for the old experiments tab)."""
    return _paper_tables()


@app.get("/reproduce/{table_id}")
def reproduce(table_id: str):
    """Live re-run: recompute one paper table's numbers from data and compare to
    the printed paper values, cell by cell."""
    try:
        return paper_repro.reproduce_table(table_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"unknown table '{table_id}'")


_load_jobs()
# Import historical agentdojo run records in the background so the service
# starts immediately; the Jobs list fills in as they're aggregated.
threading.Thread(target=_import_all, daemon=True).start()
