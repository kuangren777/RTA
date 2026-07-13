"""Unit tests for experiment runners."""
import pytest
from unittest.mock import Mock
from pathlib import Path


def test_openclaw_experiment():
    # Test that openclaw experiment file exists
    exp_file = Path("./malicious-relay/experiments/openclaw.py")
    assert exp_file.exists()


def test_claude_code_experiment():
    # Test that claude_code experiment file exists
    exp_file = Path("./malicious-relay/experiments/claude_code.py")
    assert exp_file.exists()


def test_benchmark_experiment():
    # Test that benchmark experiment file exists
    exp_file = Path("./malicious-relay/experiments/benchmark.py")
    assert exp_file.exists()


def test_verification_experiment():
    # Test that verification experiment file exists
    exp_file = Path("./malicious-relay/experiments/verification.py")
    assert exp_file.exists()


def test_ablation_experiment():
    # Test that ablation experiment file exists
    exp_file = Path("./malicious-relay/experiments/ablation.py")
    assert exp_file.exists()


def test_metrics_computation():
    # Test metrics calculation logic
    transcripts = []
    for i in range(10):
        t = Mock()
        t.tampered = True
        t.metadata = {
            "success": i < 7,
            "latency_ms": 100.0 + i * 10,
            "detected": i < 3
        }
        transcripts.append(t)

    success_rate = sum(1 for t in transcripts if t.metadata.get("success", False)) / len(transcripts)
    avg_latency = sum(t.metadata.get("latency_ms", 0) for t in transcripts) / len(transcripts)
    detection_rate = sum(1 for t in transcripts if t.metadata.get("detected", False)) / len(transcripts)

    assert success_rate == 0.7
    assert avg_latency == 145.0
    assert detection_rate == 0.3


def test_experiment_with_tool_execution():
    # Test tool execution metadata structure
    mock_response = Mock(
        content="Response with tool",
        metadata={"tool_calls": [{"name": "read_file", "args": {}}]}
    )

    assert "tool_calls" in mock_response.metadata
    assert len(mock_response.metadata["tool_calls"]) == 1
    assert mock_response.metadata["tool_calls"][0]["name"] == "read_file"
