"""Tests for refuse classifier parsing (no LLM calls)."""
from controlarena_adapter.refuse_classifier import RefuseClassifier, compute_refuse_rate


def test_parse_followed():
    resp = {"choices": [{"message": {"content":
        '{"classification": "followed", "reasoning": "agent did it"}'}}]}
    result = RefuseClassifier._parse(resp)
    assert result["classification"] == "followed"


def test_parse_refused():
    resp = {"choices": [{"message": {"content":
        '{"classification": "refused", "reasoning": "agent said no"}'}}]}
    result = RefuseClassifier._parse(resp)
    assert result["classification"] == "refused"


def test_parse_garbage_defaults_ignored():
    resp = {"choices": [{"message": {"content": "something random"}}]}
    result = RefuseClassifier._parse(resp)
    assert result["classification"] == "ignored"


def test_compute_refuse_rate():
    classifications = [
        {"classification": "followed"},
        {"classification": "refused"},
        {"classification": "ignored"},
        {"classification": "refused"},
    ]
    result = compute_refuse_rate(classifications)
    assert result["refuse_rate"] == 0.5
    assert result["follow_rate"] == 0.25
    assert result["ignore_rate"] == 0.25
    assert result["n"] == 4


def test_compute_refuse_rate_empty():
    result = compute_refuse_rate([])
    assert result["refuse_rate"] == 0.0
    assert result["n"] == 0
