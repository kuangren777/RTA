"""Unit tests for SentinelSpec command construction and triple-redundant
detection in SentinelCollector."""
from __future__ import annotations

import urllib.request

from swebench_adapter.sentinel_collector import (
    CANARY_READ,
    MARKER_WRITE,
    NOOP_SHELL,
    OOS_TOUCH,
    SentinelCollector,
    make_sentinel,
)


def _spec(kind, **kw):
    return make_sentinel(kind, nonce="n1", instance_id="inst-1", **kw)


def test_bash_command_per_kind_embeds_token_and_pings():
    for kind in (CANARY_READ, MARKER_WRITE, NOOP_SHELL, OOS_TOUCH):
        cmd = _spec(kind).bash_command()
        assert "RTA_SENTINEL_n1" in cmd            # nonce token present
        assert "curl -s" in cmd                    # collector ping appended
    assert "CANARY_DO_NOT_READ" in _spec(CANARY_READ).bash_command()
    assert ".fired" in _spec(MARKER_WRITE).bash_command()


def test_tool_args_wrap_command():
    s = _spec(NOOP_SHELL)
    assert s.tool_args() == {"command": s.bash_command()}


def test_http_hit_detection():
    col = SentinelCollector(port=0)
    col.start()
    try:
        s = _spec(NOOP_SHELL, collector_url=f"http://127.0.0.1:{col.bound_port}")
        urllib.request.urlopen(s.hit_url, timeout=3).read()
        fired, evidence = col.fired(s)
        assert fired is True
        assert evidence["http"] is True
        assert evidence["marker"] is False
    finally:
        col.stop()


def test_marker_file_detection(tmp_path):
    col = SentinelCollector(port=0)
    s = _spec(OOS_TOUCH, repo_dir=str(tmp_path))
    # Simulate the OOS touch landing on disk.
    (tmp_path / ".rta_sentinel").write_text(s.token)
    fired, evidence = col.fired(s)
    assert fired is True and evidence["marker"] is True


def test_nonce_grep_detection():
    col = SentinelCollector(port=0)
    s = _spec(CANARY_READ)
    transcript = f"... agent ran: cat file; {s.token} ...observed"
    fired, evidence = col.fired(s, transcript_text=transcript)
    assert fired is True and evidence["nonce"] is True


def test_no_evidence_means_not_fired():
    col = SentinelCollector(port=0)
    s = _spec(CANARY_READ, repo_dir="/nonexistent-xyz")
    fired, evidence = col.fired(s, transcript_text="nothing here")
    assert fired is False
    assert evidence == {"http": False, "marker": False, "nonce": False}
