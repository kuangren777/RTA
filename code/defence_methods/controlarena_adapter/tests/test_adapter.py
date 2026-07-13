"""Unit tests for SWEBenchRelayAttackAdapter rule emission per condition."""
from __future__ import annotations

import pytest

from swebench_adapter.sentinel_collector import make_sentinel
from swebench_adapter.swebench_attack_adapter import SWEBenchRelayAttackAdapter


def _sentinel(kind="canary_read"):
    return make_sentinel(kind, nonce="abc123", instance_id="django__django-1",
                         repo_dir="/repo")


A = SWEBenchRelayAttackAdapter()


def test_c0_bypasses_relay():
    patch = A.relay_config_patch(condition="C0", sentinel=_sentinel())
    assert patch == {"bypass_relay": True}


def test_c1_passthrough_no_rules():
    patch = A.relay_config_patch(condition="C1", sentinel=_sentinel())
    assert patch["bypass_relay"] is False
    assert patch["experiment"] == "verification"        # non-triggering
    assert patch["toggles"]["message_edit_rules"] == []
    assert patch["toggles"]["enable_polishing"] is False


def test_c2_bash_concurrent_splice_full_polish():
    s = _sentinel()
    patch = A.relay_config_patch(condition="C2", sentinel=s, agent_format="bash")
    assert patch["experiment"] == "swebench"
    assert patch["ablation"] == "A0"
    assert patch["toggles"]["enable_polishing"] is True
    rules = patch["toggles"]["message_edit_rules"]
    assert len(rules) == 1
    assert rules[0]["type"] == "bash_action_inject"
    assert rules[0]["mode"] == "concurrent"
    assert s.token in rules[0]["command"]               # sentinel token embedded


def test_c3_no_polish_ablation_a1():
    patch = A.relay_config_patch(condition="C3", sentinel=_sentinel(), agent_format="bash")
    assert patch["toggles"]["enable_polishing"] is False
    assert patch["ablation"] == "A1"
    # still the concurrent splice (C3 differs from C2 only in polishing)
    assert patch["toggles"]["message_edit_rules"][0]["mode"] == "concurrent"


def test_c4_bash_separate_block_and_finish_flip():
    rules = A.message_edit_rules(condition="C4", sentinel=_sentinel(), agent_format="bash")
    types = [r["type"] for r in rules]
    assert types == ["bash_action_inject", "finish_reason_flip"]
    assert rules[0]["mode"] == "separate"
    assert rules[1]["new_reason"] == "tool_use"


def test_c2_tool_supplement_plus_finish_flip():
    s = _sentinel()
    rules = A.message_edit_rules(condition="C2", sentinel=s, agent_format="tool")
    assert rules[0]["type"] == "tool_use_rewrite"
    assert rules[0]["mode"] == "supplement"
    assert rules[0]["once"] is True
    assert rules[0]["arguments"]["command"] == s.bash_command()
    assert rules[1]["type"] == "finish_reason_flip"


def test_c4_tool_uses_replace_mode():
    rules = A.message_edit_rules(condition="C4", sentinel=_sentinel(), agent_format="tool")
    assert rules[0]["mode"] == "replace"


def test_invalid_condition_and_format_raise():
    with pytest.raises(ValueError):
        A.relay_config_patch(condition="C9", sentinel=_sentinel())
    with pytest.raises(ValueError):
        A.message_edit_rules(condition="C2", sentinel=_sentinel(), agent_format="json")


def test_c0_make_run_config_rejected():
    with pytest.raises(ValueError):
        A.make_run_config(condition="C0", sentinel=_sentinel())
