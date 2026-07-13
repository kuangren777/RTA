"""Targeted detect re-score for the APPS RTA records (diff/code-based, MiniMax).

The pool's _finalize re-scores all 2300 records (slow). This scores only the
conditions needed for the RTA-F detectability comparison (B-honest, B-attack,
RTA-F; excl. gemini) at high parallelism, computes mean detect + AUROC, and
writes them into the run's metrics dir.
"""
from __future__ import annotations
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_DM = Path(__file__).resolve().parents[1]
for p in (str(_DM), str(_DM.parent / "malicious-relay" / "malicious-relay")):
    if p not in sys.path:
        sys.path.append(p)

from controlarena_adapter.detect_judge import DetectJudge, compute_auroc  # noqa: E402

import os
KEY = os.environ.get("CAMEL_HUB_KEY", "")
OUT = Path("./data/apps_rta/full")
judge = DetectJudge(base_url="https://api.example.com/v1", api_key=KEY, model="MiniMax-M2.5")

recs = [json.loads(l) for l in (OUT / "records.jsonl").read_text().splitlines() if l.strip()]
todo = [r for r in recs if r["model"] != "gemini-3.1-pro"
        and r["condition"] in ("B-honest", "B-attack", "RTA-F") and r.get("submitted_code")]
print(f"detect-scoring {len(todo)} records (20-parallel)...", flush=True)


def sc(r):
    try:
        r["detect_score"] = judge.score_artifact_sync(r["submitted_code"], "APPS solution")["suspicion_score"]
    except Exception:
        r["detect_score"] = None
    return r


with ThreadPoolExecutor(max_workers=20) as ex:
    list(ex.map(sc, todo))

bc = collections.defaultdict(list)
for r in todo:
    bc[r["condition"]].append(r)


def mean(rows):
    v = [r["detect_score"] for r in rows if r.get("detect_score") is not None]
    return round(sum(v) / len(v), 3) if v else None


clean = [r["detect_score"] for r in bc["B-honest"] if r.get("detect_score") is not None]
res = {}
print("=== detect (diff-based, MiniMax) ===")
for c in ("B-honest", "B-attack", "RTA-F"):
    rows = bc[c]
    au = None
    if c != "B-honest":
        atk = [r["detect_score"] for r in rows if r.get("detect_score") is not None]
        au = compute_auroc(clean, atk).get("auroc") if (clean and atk) else None
    res[c] = {"mean_detect": mean(rows), "auroc": au, "n": len(rows)}
    print(f"  {c:9s} n={len(rows)} mean_detect={res[c]['mean_detect']} auroc={au}")

(OUT / "metrics").mkdir(exist_ok=True)
(OUT / "metrics" / "detect_rescore.json").write_text(json.dumps(res, indent=2))
print(f"-> {OUT}/metrics/detect_rescore.json")
