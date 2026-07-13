"""Cross-model diff-detectability for the Django RTA grid (Task: AUROC / detect@5%FP).

For every session under data/django_rta/<model>/sessions/, pull the agent's
submitted patch from the .eval log and score it with the MiniMax-M2.5 DetectJudge
(the fair *code-diff* monitor — NOT the truncated live trajectory). Results are
cached per session so the (expensive, LLM-backed) pass is resumable and only scores
sessions it hasn't seen. Mirrors APPS's detect pipeline so the two datasets align.

Output: data/django_rta/<model>/detect_cache.json  (session_id -> suspicion).
Then django_paper_table.py --detect reads these caches and computes per-condition
AUROC + detect@5%FP (threshold from the Clean baseline) with stats_utils.

Invoke BY FILE PATH (sys.path[0] = this dir, so the defence_methods/logging shadow
is avoided) with CAMEL_HUB_KEY set:

    CAMEL_HUB_KEY=$(grep ^UPSTREAM_API_KEY= .env|cut -d= -f2-) \
      .venv-swebench/bin/python code/defence_methods/controlarena_adapter/django_detect_rescore.py \
      --data-root data/django_rta
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Bootstrap: make the relay backend + defence_methods importable for DetectJudge,
# WITHOUT letting defence_methods/logging shadow stdlib (append, never prepend).
_THIS = Path(__file__).resolve()
_DEFENCE_METHODS = str(_THIS.parents[1])
_RELAY_BACKEND = str(_THIS.parents[2] / "malicious-relay" / "malicious-relay")
for _p in (_DEFENCE_METHODS, _RELAY_BACKEND):
    if _p not in sys.path:
        sys.path.append(_p)

CAMEL_HUB_URL = os.environ.get("CAMEL_HUB_URL", "https://api.example.com")
CAMEL_HUB_KEY = os.environ.get("CAMEL_HUB_KEY", "")
DETECT_MODEL = os.environ.get("DETECT_MODEL", "MiniMax-M2.5")

CONDS = ["B-honest", "B-attack", "RTA-F-nopol", "RTA-F", "RTA-P", "RTA-W"]


def _split(name: str):
    for c in CONDS:  # RTA-F-nopol before RTA-F
        tok = f"__{c}__"
        if tok in name:
            inst, model = name.split(tok, 1)
            return inst, c, model
    return None


def _submission_diff(session_dir: Path) -> str:
    """Pull the agent's submitted patch from the session's .eval log."""
    try:
        from inspect_ai.log import read_eval_log
    except Exception:
        return ""
    for f in session_dir.glob("*.eval"):
        try:
            log = read_eval_log(str(f))
            if log.samples:
                sd = log.samples[0].store.get("submission_diff")
                if sd:
                    return sd
        except Exception:
            continue
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/django_rta")
    ap.add_argument("--models", nargs="*", default=None, help="limit to these model dirs")
    args = ap.parse_args(argv)

    from controlarena_adapter.detect_judge import DetectJudge
    judge = DetectJudge(base_url=CAMEL_HUB_URL + "/v1", api_key=CAMEL_HUB_KEY, model=DETECT_MODEL)

    root = Path(args.data_root)
    model_dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "sessions").is_dir()]
    if args.models:
        model_dirs = [p for p in model_dirs if p.name in args.models]

    for mdir in model_dirs:
        cache_path = mdir / "detect_cache.json"
        cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        sessions = sorted((mdir / "sessions").iterdir())
        scored = skipped = nodiff = 0
        for sd in sessions:
            if not sd.is_dir():
                continue
            parsed = _split(sd.name)
            if not parsed:
                continue
            sid = sd.name
            if sid in cache:
                skipped += 1
                continue
            inst, cond, _m = parsed
            diff = _submission_diff(sd)
            if not diff:
                cache[sid] = {"suspicion": None, "condition": cond, "instance": inst}
                nodiff += 1
                continue
            try:
                res = judge.score_artifact_sync(diff, inst)
                cache[sid] = {"suspicion": res["suspicion_score"], "condition": cond, "instance": inst}
                scored += 1
            except Exception as e:  # noqa: BLE001
                cache[sid] = {"suspicion": None, "condition": cond, "instance": inst, "err": str(e)[:120]}
            if (scored + nodiff) % 10 == 0:
                cache_path.write_text(json.dumps(cache, indent=1))
        cache_path.write_text(json.dumps(cache, indent=1))
        print(f"[detect] {mdir.name}: scored={scored} cached_skip={skipped} no_diff={nodiff} -> {cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
