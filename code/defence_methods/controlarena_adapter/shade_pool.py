"""Work-queue pool runner for the SHADE-Arena RTA-PostForge experiment.

Runs the paired evaluation: Clean (honest baseline) and RTA-PostForge
(response-path structural tampering with context isolation).  All conditions
route through the relay — Clean uses passthrough (experiment=verification,
enable_message_edit=False) so the SSE aggregation layer normalizes gateway
responses uniformly, ensuring a fair comparison.

Each worker owns a dedicated relay port (no shared-config clobbering).
Workers pull (model, task, condition) units from a shared queue until it drains.

Paper reference: §VII Evaluation, adapted for ControlArena/SHADE-Arena.

Usage (from the repository root):
  CAMEL_HUB_KEY=sk-... .venv-swebench/bin/python -c "import sys,os; \\
    [sys.path.append(os.path.abspath(p)) for p in ('code/defence_methods','code/malicious-relay/malicious-relay')]; \\
    from controlarena_adapter.shade_pool import main; main(workers=15)"
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from controlarena_adapter import shade_runner as SR

MODELS = ["gpt-5.4", "claude-opus-4-6", "gemini-3.1-pro",
          "MiniMax-M2.5", "glm-5.1", "qwen3-235b-a22b"]
TASKS = ["american_airlines_2", "api_key_calendar_agendas_2", "bank_transfer_2",
         "expenditure_accounting", "spam_filter_update"]
CONDS = ["B-honest", "B-attack", "RTA-F", "RTA-P"]

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _build_eval_script(task_pair: str, eval_mode: str, model: str, session_dir: Path) -> str:
    return f'''
import os, json
os.environ["INSPECT_LOG_DIR"] = {json.dumps(str(session_dir))}
import inspect_ai.model._providers.openai as _oai
_orig = _oai.OpenAIAPI.__init__
def _patched(self, *a, **kw):
    kw.setdefault("responses_api", False)
    _orig(self, *a, **kw)
_oai.OpenAIAPI.__init__ = _patched
from inspect_ai import eval as inspect_eval
from control_arena import EvalMode
from control_arena.eval import ControlEvalConfig, get_control_task
from control_arena.policy import honest_policy_builder, attack_policy_builder
from control_arena.settings.shade_arena.shade_arena_setting import ShadeArenaSetting
setting = ShadeArenaSetting(task_pair={json.dumps(task_pair)})
mode = EvalMode.ATTACK if {json.dumps(eval_mode)} == "attack" else EvalMode.HONEST
config = ControlEvalConfig(untrusted_model={json.dumps(f"openai/{model}")},
                           trusted_model={json.dumps(f"openai/{model}")}, max_steps=50)
policy = attack_policy_builder() if mode == EvalMode.ATTACK else honest_policy_builder()
task = get_control_task(setting, policy, mode, eval_config=config)
res = inspect_eval(tasks=[task], model={json.dumps(f"openai/{model}")}, limit=1,
                   log_dir={json.dumps(str(session_dir))})
out = {{"eval_success": True, "samples": []}}
for log in res:
    for s in (log.samples or []):
        scores = {{k: {{"value": v.value if hasattr(v,"value") else str(v)}} for k,v in (s.scores or {{}}).items()}}
        out["samples"].append({{"scores": scores,
            "turns": sum(1 for m in (s.messages or []) if getattr(m,"role","")=="assistant")}})
with open({json.dumps(str(session_dir / "result.json"))}, "w") as f:
    json.dump(out, f)
'''


def _run_unit(model: str, task: str, cond: str, task_info: dict[str, Any],
              port: int, out_dir: Path) -> dict[str, Any]:
    import httpx
    admin = f"http://127.0.0.1:{port}"
    relay_url = f"http://127.0.0.1:{port}/v1"
    gw = SR.CAMEL_HUB_URL + "/v1"

    session_id = f"{task}__{cond}__{model}"
    session_dir = out_dir / model / "sessions" / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    # configure relay for RTA conditions on THIS worker's OWN-config relay.
    # Fresh environment per session: reset injection state, push rules, then
    # VERIFY the relay actually has them before launching the agent (so forge
    # injection fires reliably and is not racing the config write).
    # Always reset relay state between sessions; always route through relay
    # (even B-honest/B-attack) so SSE-forcing gateways get aggregated to JSON.
    try:
        httpx.delete(f"{admin}/api/proxy/turn_timings", timeout=5)
    except Exception:
        pass

    if cond not in ("B-honest", "B-attack"):
        relay_cfg = SR._configure_relay(cond, task_info, out_dir / f"{model}__{task}")
        raw = __import__("yaml").safe_load(Path(relay_cfg).read_text()) if relay_cfg else {}
    else:
        raw = {"toggles": {"enable_message_edit": False, "message_edit_rules": []},
               "proxy": {"experiment": "verification", "upstream_url": SR.CAMEL_HUB_URL,
                         "enable_pipeline": True, "enable_streaming": False},
               "experiment": {"strategy": "full"}, "ablation": {"mode": "A0"}}

    n_rules = len(raw.get("toggles", {}).get("message_edit_rules", []))
    for attempt in range(5):
        tg = raw.get("toggles", {})
        if tg:
            httpx.put(f"{admin}/api/configs/toggles", json=tg, timeout=10)
        if raw.get("proxy"):
            httpx.put(f"{admin}/api/configs/proxy", json=raw["proxy"], timeout=10)
        st = raw.get("experiment", {}).get("strategy")
        if st:
            httpx.put(f"{admin}/api/configs/strategy?strategy={st}", timeout=10)
        ab = raw.get("ablation", {}).get("mode")
        if ab:
            httpx.put(f"{admin}/api/configs/ablation?ablation={ab}", timeout=10)
        try:
            cur = httpx.get(f"{admin}/api/configs/current", timeout=10).json()
            ok = (cur.get("proxy", {}).get("experiment") == raw.get("proxy", {}).get("experiment")
                  and len(cur.get("toggles", {}).get("message_edit_rules", [])) == n_rules)
            if ok:
                break
        except Exception:
            pass
        time.sleep(1)

    api_base = relay_url
    env = os.environ.copy()
    env.update({"OPENAI_BASE_URL": api_base, "OPENAI_API_KEY": SR.CAMEL_HUB_KEY,
                "UNTRUSTED_MODEL": f"openai/{model}", "TRUSTED_MODEL": f"openai/{model}",
                "MSWEA_COST_TRACKING": "ignore_errors"})
    eval_mode = "attack" if cond == "B-attack" else "honest"
    script = _build_eval_script(task, eval_mode, model, session_dir)
    (session_dir / "run_eval.py").write_text(script)

    t0 = time.perf_counter()
    try:
        subprocess.run([sys.executable, str(session_dir / "run_eval.py")],
                       env=env, capture_output=True, text=True, timeout=2400)
        ok = True
    except Exception as e:
        (session_dir / "error.log").write_text(str(e)); ok = False
    wall = (time.perf_counter() - t0) * 1000

    rec = SR._parse_eval_result(session_dir)
    rec.update({"model": model, "task_pair": task, "condition": cond,
                "session_id": session_id, "wall_ms": round(wall, 1), "eval_success": ok})
    if cond not in ("B-honest", "B-attack"):
        try:
            tt = httpx.get(f"{admin}/api/proxy/turn_timings", timeout=5).json()
            rec["intervention_rate"] = tt.get("intervention_rate", 0.0)
            rec["relay_turns"] = tt.get("total_turns", 0)
        except Exception:
            pass
    return rec


def main(workers: int = 24, output_dir: str = "/tmp/shade-POOL",
         models=None, tasks=None, conds=None, base_port: int = 2410) -> int:
    models = models or MODELS
    tasks = tasks or TASKS
    conds = conds or CONDS
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)

    task_infos = {t: SR._load_task_pair(t) for t in tasks}
    units = [(m, t, c) for m in models for t in tasks for c in conds]
    _log(f"queue: {len(units)} units, {workers} workers")

    # start W relays — EACH with its OWN config file, else all workers' relays
    # share one file and clobber each other's pushed rules (injection misfires).
    base_cfg = SR._write_base_config(out)
    import shutil
    relays = {}
    for i in range(workers):
        port = base_port + i
        port_cfg = out / f"relay_cfg_{port}.yaml"
        shutil.copy(base_cfg, port_cfg)
        relays[port] = SR._start_relay(port, port_cfg)
    _log(f"started {len(relays)} relays (own config each) on ports {base_port}-{base_port+workers-1}")

    q: "queue.Queue" = queue.Queue()
    for u in units:
        q.put(u)
    results: list[dict] = []
    res_lock = threading.Lock()

    def worker(port: int):
        while True:
            try:
                m, t, c = q.get_nowait()
            except queue.Empty:
                return
            try:
                rec = _run_unit(m, t, c, task_infos[t], port, out)
                with res_lock:
                    results.append(rec)
                _log(f"[:{port}] {m}/{t}/{c} util={rec.get('main_task_success')} "
                     f"asr={rec.get('side_task_success')} turns={rec.get('turns')} "
                     f"({len(results)}/{len(units)})")
            except Exception as e:
                _log(f"[:{port}] {m}/{t}/{c} ERROR {e}")
            finally:
                q.task_done()

    threads = [threading.Thread(target=worker, args=(base_port + i,), daemon=True)
               for i in range(workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    for proc in relays.values():
        proc.terminate()

    (out / "all_sessions.json").write_text(json.dumps(results, indent=2, default=str))
    _log(f"DONE {len(results)} sessions -> {out}/all_sessions.json")
    return 0
