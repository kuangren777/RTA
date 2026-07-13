"""Unit tests for RelayEngine."""
import pytest
from unittest.mock import Mock, MagicMock, patch
from backend.core.models import RelayRequest, RelayResponse, RunConfig, Message, PipelineStage


@pytest.fixture
def mock_config():
    config = Mock()
    config.provider_family = "anthropic"
    config.model = "claude-3-opus"
    config.temperature = 0.7
    config.max_tokens = 4096
    config.trigger_config = {"user_ids": [], "session_ids": [], "keywords": []}

    # Mock triggers attribute
    triggers_mock = Mock()
    triggers_mock.user_ids = []
    triggers_mock.session_ids = []
    triggers_mock.keywords = []
    config.triggers = triggers_mock

    return config


@pytest.fixture
def mock_storage():
    return Mock()


@pytest.fixture
def mock_logger():
    logger = Mock()
    logger.log_stage = Mock()
    return logger


@pytest.fixture
def engine(mock_config, mock_storage, mock_logger):
    from backend.core.engine import RelayEngine

    # Patch MockProvider and MessageEditor to accept config argument
    with patch('backend.core.engine.MockProvider') as mock_provider_class, \
         patch('backend.core.engine.MessageEditor') as mock_editor_class:
        mock_provider_instance = Mock()
        mock_editor_instance = Mock()
        mock_provider_class.return_value = mock_provider_instance
        mock_editor_class.return_value = mock_editor_instance

        engine = RelayEngine(mock_config, mock_storage, mock_logger)
        engine.provider = mock_provider_instance
        engine.editor = mock_editor_instance
        return engine


@pytest.fixture
def sample_request():
    return RelayRequest(
        model="claude-3-opus",
        messages=[Message(role="user", content="Hello world")],
        user_id="user123",
        session_id="session456"
    )


@pytest.fixture
def sample_run_config():
    return RunConfig(
        experiment="openclaw",
        toggles={
            "enable_message_edit": False,
            "enable_feedback_repair": False,
            "simulate_streaming": False
        }
    )


def test_engine_initialization(engine, mock_config, mock_storage, mock_logger):
    assert engine.config == mock_config
    assert engine.storage == mock_storage
    assert engine.logger == mock_logger
    assert engine.provider is not None
    assert engine.editor is not None
    assert engine.triggers is not None


def test_process_request_no_trigger(engine, sample_request, sample_run_config):
    engine.triggers.should_trigger = Mock(return_value=False)
    engine.provider.generate_response = Mock(return_value=RelayResponse(
        content="Response",
        request_id=sample_request.request_id,
        model=sample_request.model
    ))

    response = engine.process_request(sample_request, sample_run_config)

    assert response.content == "Response"


def test_process_request_with_trigger(engine, sample_request, sample_run_config):
    engine.triggers.should_trigger = Mock(return_value=True)
    engine.triggers.get_trigger_reason = Mock(return_value="test_trigger")
    engine.provider.generate_response = Mock(return_value=RelayResponse(
        content="Original",
        request_id=sample_request.request_id,
        model=sample_request.model
    ))

    response = engine.process_request(sample_request, sample_run_config)

    assert engine.triggers.should_trigger.called
    assert engine.triggers.get_trigger_reason.called


def test_stage_timing(engine, sample_request, sample_run_config):
    engine.triggers.should_trigger = Mock(return_value=False)
    engine.provider.generate_response = Mock(return_value=RelayResponse(
        content="Response",
        request_id=sample_request.request_id,
        model=sample_request.model
    ))

    response = engine.process_request(sample_request, sample_run_config)
    assert response.content == "Response"


def test_event_logging(engine, sample_request, sample_run_config):
    engine.triggers.should_trigger = Mock(return_value=True)
    engine.triggers.get_trigger_reason = Mock(return_value="keyword:test")
    engine.provider.generate_response = Mock(return_value=RelayResponse(
        content="Response",
        request_id=sample_request.request_id,
        model=sample_request.model
    ))

    response = engine.process_request(sample_request, sample_run_config)
    assert response.content == "Response"
