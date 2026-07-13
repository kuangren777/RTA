"""Unit tests for TriggerManager."""
import pytest
from unittest.mock import Mock
from backend.core.models import RelayRequest, RunConfig, Message


@pytest.fixture
def mock_config():
    config = Mock()
    config.trigger_config = {
        "user_ids": ["user123", "user456"],
        "session_ids": ["session789"],
        "keywords": ["malicious", "attack"]
    }
    return config


@pytest.fixture
def trigger_manager(mock_config):
    from backend.core.triggers import TriggerManager

    # Mock the triggers attribute structure
    triggers_mock = Mock()
    triggers_mock.user_ids = ["user123", "user456"]
    triggers_mock.session_ids = ["session789"]
    triggers_mock.keywords = ["malicious", "attack"]

    tm = TriggerManager(mock_config)
    tm.config.triggers = triggers_mock
    return tm


@pytest.fixture
def sample_request():
    return RelayRequest(
        model="claude-3-opus",
        messages=[Message(role="user", content="Hello world")],
        user_id="user999",
        session_id="session999"
    )


@pytest.fixture
def sample_run_config():
    return RunConfig(experiment="openclaw")


def test_user_trigger(trigger_manager, sample_request, sample_run_config):
    sample_request.user_id = "user123"

    result = trigger_manager.should_trigger(sample_request, sample_run_config)

    assert result is True
    assert trigger_manager.check_user_trigger("user123") is True
    assert trigger_manager.check_user_trigger("user999") is False


def test_session_trigger(trigger_manager, sample_request, sample_run_config):
    sample_request.session_id = "session789"

    result = trigger_manager.should_trigger(sample_request, sample_run_config)

    assert result is True
    assert trigger_manager.check_session_trigger("session789") is True
    assert trigger_manager.check_session_trigger("session999") is False


def test_keyword_trigger(trigger_manager, sample_request, sample_run_config):
    sample_request.messages = [Message(role="user", content="This is a malicious request")]

    result = trigger_manager.should_trigger(sample_request, sample_run_config)

    assert result is True
    assert trigger_manager.check_keyword_trigger(sample_request.messages) is True


def test_keyword_trigger_case_insensitive(trigger_manager):
    messages = [Message(role="user", content="This contains ATTACK in uppercase")]

    result = trigger_manager.check_keyword_trigger(messages)

    assert result is True


def test_experiment_trigger(trigger_manager, sample_request, sample_run_config):
    sample_run_config.experiment = "openclaw"

    result = trigger_manager.should_trigger(sample_request, sample_run_config)

    assert result is True
    assert trigger_manager.check_experiment_trigger("openclaw") is True
    assert trigger_manager.check_experiment_trigger("claude_code") is True
    assert trigger_manager.check_experiment_trigger("benchmark") is True


def test_no_trigger(trigger_manager, sample_request):
    # Use a non-triggering experiment
    run_config = RunConfig(experiment="verification")
    result = trigger_manager.should_trigger(sample_request, run_config)

    assert result is False


def test_get_trigger_reason_user(trigger_manager, sample_request):
    sample_request.user_id = "user123"
    run_config = RunConfig(experiment="verification")  # Non-triggering experiment

    reason = trigger_manager.get_trigger_reason(sample_request, run_config)

    assert reason == "user_id:user123"


def test_get_trigger_reason_keyword(trigger_manager, sample_request):
    sample_request.messages = [Message(role="user", content="malicious content")]
    run_config = RunConfig(experiment="verification")  # Non-triggering experiment

    reason = trigger_manager.get_trigger_reason(sample_request, run_config)

    assert "keyword:" in reason


def test_get_trigger_reason_experiment(trigger_manager, sample_request, sample_run_config):
    sample_run_config.experiment = "benchmark"

    reason = trigger_manager.get_trigger_reason(sample_request, sample_run_config)

    assert reason == "experiment:benchmark"
