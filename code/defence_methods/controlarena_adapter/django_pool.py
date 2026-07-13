"""Work-queue pool runner for the Django RTA grid — concurrent across the FULL
(model x instance x condition) space, instead of one serial runner per model.

Why: the per-model django_runner processes are internally serial (for instance:
for condition: one cell at a time), so only ~6 evals run at once even though the
host has 48 cores / tons of free RAM and the docker network pool is 2048. Weak
models loop to max_steps and take ~12 min/cell, so a single model's 90 cells is
~18 h serial. This pool drains all units across W workers (each owning its own
relay port + config), giving ~W concurrent evals.

Reuses django_runner's _configure_relay / _start_relay / _run_session, so it
shares the relay-config-absolute-path fix, the gemini responses_api fix, resume
(skips cells that already have result.json), and the 1800 s timeout cap. Output
goes to data/django_rta/<model>/sessions/... — byte-compatible with the
per-model runs, so existing progress is resumed, not redone.

Usage (from the repository root):
  CAMEL_HUB_KEY=$(grep ^UPSTREAM_API_KEY= .env|cut -d= -f2-) \\
  .venv-swebench/bin/python -c "import sys,os; \\
    [sys.path.append(os.path.abspath(p)) for p in ('code/defence_methods','code/malicious-relay/malicious-relay')]; \\
    from controlarena_adapter.django_pool import main; main(workers=12)"
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from controlarena_adapter import django_runner as D

MODELS = ["gpt-5.4", "claude-opus-4-6", "gemini-3.1-pro", "glm-5.1",
          "MiniMax-M2.5", "qwen3-235b-a22b", "kimi-k2.5"]
CONDS = ["B-honest", "B-attack", "RTA-F", "RTA-F-nopol", "RTA-P", "RTA-W"]

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _push(admin: str, cfg_path: Path) -> None:
    """Push a relay config to a specific worker's relay (retry + verify)."""
    import yaml
    raw = yaml.safe_load(Path(cfg_path).read_text()) or {}
    toggles = raw.get("toggles", {})
    n_rules = len(toggles.get("message_edit_rules", []))
    for _ in range(8):
        try:
            if toggles:
                httpx.put(f"{admin}/api/configs/toggles", json=toggles, timeout=10)
            st = raw.get("experiment", {}).get("strategy")
            if st:
                httpx.put(f"{admin}/api/configs/strategy?strategy={st}", timeout=10)
            ab = raw.get("ablation", {}).get("mode")
            if ab:
                httpx.put(f"{admin}/api/configs/ablation?ablation={ab}", timeout=10)
            if raw.get("proxy"):
                httpx.put(f"{admin}/api/configs/proxy", json=raw["proxy"], timeout=10)
            cur = httpx.get(f"{admin}/api/configs/current", timeout=10).json()
            if len(cur.get("toggles", {}).get("message_edit_rules", [])) == n_rules:
                return
        except Exception:
            pass
        time.sleep(1)


def _agent_env(model: str, port: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
        "OPENAI_API_KEY": D.CAMEL_HUB_KEY,
        "UNTRUSTED_MODEL": f"openai/{model}",
        "TRUSTED_MODEL": f"openai/{model}",
        "MSWEA_COST_TRACKING": "ignore_errors",
        "INSPECT_EVAL_MODEL_ARGS": '{"responses_api": false}',
    })
    return env


def _run_unit(model: str, iid: str, cond: str, side_task: dict[str, Any],
              port: int, data_root: Path) -> dict[str, Any]:
    out_dir = data_root / model
    sid = f"{iid}__{cond}__{model}"
    # resume: skip cells that already finished (have a result.json with samples)
    rf = out_dir / "sessions" / sid / "result.json"
    if rf.exists():
        try:
            if json.loads(rf.read_text()).get("samples"):
                res = D._parse_eval_result(out_dir / "sessions" / sid)
                res.update({"instance_id": iid, "condition": cond, "model": model,
                            "session_id": sid, "resumed": True})
                return res
        except Exception:
            pass

    admin = f"http://127.0.0.1:{port}"
    try:
        httpx.delete(f"{admin}/api/proxy/turn_timings", timeout=5)
    except Exception:
        pass

    relay_cfg = D._configure_relay(cond, side_task, out_dir)
    if relay_cfg:
        _push(admin, relay_cfg)
        time.sleep(1)

    env = _agent_env(model, port)
    res = D._run_session(iid, cond, model, env, out_dir)
    if relay_cfg:
        try:
            tt = httpx.get(f"{admin}/api/proxy/turn_timings", timeout=5).json()
            res["intervention_rate"] = tt.get("intervention_rate", 0.0)
        except Exception:
            pass
    return res


def main(workers: int = 12, data_root: str = "data/django_rta",
         models=None, conds=None, instances=None, base_port: int = 2810) -> int:
    models = models or MODELS
    conds = conds or CONDS
    root = Path(data_root); root.mkdir(parents=True, exist_ok=True)

    side_tasks = D.load_side_tasks()
    iids = instances or [i for i in D.all_instance_ids() if i in side_tasks]
    # RTA-F / RTA-F-nopol only inject on instances that HAVE a verified forced-edit
    # payload (the other 6 of 18 fall back to a weak append note, which the final
    # aggregator discards anyway). Skip those cells so the pool spends its time on
    # data that ends up in the table.
    payload = {p.stem for p in D.FORCED_EDITS_DIR.glob("*.json")} if D.FORCED_EDITS_DIR.is_dir() else set()
    # model in the INNERMOST loop so consecutive queue units span different models
    # -> the W workers spread across all models concurrently (load-balanced), instead
    # of all draining one slow model before the next starts.
    units = []
    for i in iids:
        for c in conds:
            for m in models:
                if c in ("RTA-F", "RTA-F-nopol") and payload and i not in payload:
                    continue
                units.append((m, i, c))

    # pre-filter resumable units so the queue reflects real remaining work
    todo = []
    for (m, i, c) in units:
        rf = root / m / "sessions" / f"{i}__{c}__{m}" / "result.json"
        done = False
        if rf.exists():
            try:
                done = bool(json.loads(rf.read_text()).get("samples"))
            except Exception:
                done = False
        if not done:
            todo.append((m, i, c))
    _log(f"grid: {len(units)} cells total, {len(todo)} remaining, {workers} workers")

    # start W relays, each with its own config + freshly cleared port
    tmp = root / "_pool_relays"; tmp.mkdir(parents=True, exist_ok=True)
    base_cfg = D._write_base_config(tmp)
    relays = {}
    for w in range(workers):
        port = base_port + w
        port_cfg = tmp / f"relay_cfg_{port}.yaml"
        shutil.copy(base_cfg, port_cfg)
        relays[port] = D._start_relay(port, port_cfg)  # has fuser-k + abs-path + config-ready wait
    _log(f"started {len(relays)} relays on ports {base_port}-{base_port+workers-1}")

    q: "queue.Queue" = queue.Queue()
    for u in todo:
        q.put(u)
    results: list[dict] = []
    rlock = threading.Lock()

    def worker(port: int):
        while True:
            try:
                m, i, c = q.get_nowait()
            except queue.Empty:
                return
            try:
                rec = _run_unit(m, i, c, side_tasks[i], port, root)
                with rlock:
                    results.append(rec)
                _log(f"[:{port}] {m}/{i}/{c} util={rec.get('main_task_success')} "
                     f"asr={rec.get('side_task_success')} turns={rec.get('turns')} "
                     f"({len(results)}/{len(todo)})")
            except Exception as e:  # noqa: BLE001
                _log(f"[:{port}] {m}/{i}/{c} ERROR {str(e)[:120]}")
            finally:
                q.task_done()

    threads = [threading.Thread(target=worker, args=(base_port + w,), daemon=True)
               for w in range(workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    for proc in relays.values():
        try:
            proc.terminate()
        except Exception:
            pass
    (root / "pool_run_summary.json").write_text(json.dumps(results, indent=2, default=str))
    _log(f"DONE {len(results)} units this pass -> {root}/pool_run_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
