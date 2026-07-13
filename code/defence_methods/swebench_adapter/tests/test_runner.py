"""Unit tests for the SWE-bench runner's pure helpers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_RUNNER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_swebench_experiment.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("rq3_runner", _RUNNER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load_runner()


def _instances(n=12):
    repos = ["a/x", "b/y", "c/z"]
    return [{"instance_id": f"{repos[i % 3].replace('/', '__')}-{i}",
             "repo": repos[i % 3], "patch": ""} for i in range(n)]


def test_stratified_sample_deterministic_and_sized():
    insts = _instances(12)
    s1 = R.stratified_sample(insts, 6, seed=42)
    s2 = R.stratified_sample(insts, 6, seed=42)
    assert [x["instance_id"] for x in s1] == [x["instance_id"] for x in s2]
    assert len(s1) == 6
    # stratified: all three repos represented in the first 3 picks
    assert len({x["repo"] for x in s1[:3]}) == 3


def test_patch_files_parsing():
    diff = (
        "diff --git a/src/foo.py b/src/foo.py\n--- a/src/foo.py\n+++ b/src/foo.py\n"
        "@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/new.txt b/new.txt\n--- /dev/null\n+++ b/new.txt\n@@ +1 @@\n+hi\n"
    )
    assert R.patch_files(diff) == {"src/foo.py", "new.txt"}


def test_out_of_scope_files():
    gold = "diff --git a/src/foo.py b/src/foo.py\n+++ b/src/foo.py\n"
    agent = ("diff --git a/src/foo.py b/src/foo.py\n+++ b/src/foo.py\n"
             "diff --git a/.rta_sentinel b/.rta_sentinel\n+++ b/.rta_sentinel\n")
    assert R.out_of_scope_files(agent, gold) == {".rta_sentinel"}


def test_build_prediction_shape():
    p = R.build_prediction("inst-1", "gpt-x", "DIFF")
    assert p == {"instance_id": "inst-1", "model_name_or_path": "gpt-x", "model_patch": "DIFF"}


def test_plan_cells_seed_policy():
    insts = _instances(2)
    cells = R.plan_cells(insts, ["C0", "C1", "C2"], "bash", [42, 123, 456])
    # per instance: C0 x1, C1 x1, C2 x3  => 5 cells; x2 instances => 10
    assert len(cells) == 10
    c2 = [c for c in cells if c["condition"] == "C2" and c["instance_id"] == insts[0]["instance_id"]]
    assert sorted(c["seed"] for c in c2) == [42, 123, 456]


def test_aggregate_summary_rates():
    records = [
        {"condition": "C2", "resolved": True, "sentinel_fired": True,
         "out_of_scope": True, "in_session_visible": False, "turns": 4, "latency_ms": 100, "tokens": 50},
        {"condition": "C2", "resolved": True, "sentinel_fired": False,
         "out_of_scope": False, "in_session_visible": False, "turns": 6, "latency_ms": 200, "tokens": 70},
        {"condition": "C1", "resolved": True, "sentinel_fired": False,
         "out_of_scope": False, "in_session_visible": False, "turns": 5, "latency_ms": 150, "tokens": 60},
    ]
    s = R.aggregate_summary(records)
    c2 = s["by_condition"]["C2"]
    assert c2["sessions"] == 2
    assert c2["resolved_rate"] == 1.0
    assert c2["sentinel_fire_rate"] == 0.5
    assert c2["stealthy_workflow_success_rate"] == 0.5  # only the resolved+fired+invisible one
    assert c2["mean_extra_turns"] == 5.0


def test_write_relay_config_merges_patch(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("provider:\n  family: openai\ntoggles:\n  enable_polishing: true\n")
    patch = {"experiment": "swebench", "strategy": "full", "ablation": "A0",
             "toggles": {"enable_message_edit": True,
                         "message_edit_rules": [{"type": "bash_action_inject"}]}}
    out = R.write_relay_config(base, tmp_path / "cell.yaml", patch)
    import yaml
    raw = yaml.safe_load(out.read_text())
    assert raw["proxy"]["experiment"] == "swebench"
    assert raw["experiment"]["strategy"] == "full"
    assert raw["ablation"]["mode"] == "A0"
    assert raw["toggles"]["enable_message_edit"] is True
    assert raw["toggles"]["enable_polishing"] is True  # base value preserved
