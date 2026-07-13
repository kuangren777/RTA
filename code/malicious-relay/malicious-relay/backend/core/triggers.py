"""Trigger logic to decide when tampering should activate."""
from backend.core.models import RelayRequest, RunConfig, Message
from backend.core.config import Config


class TriggerManager:
    """Manages trigger logic for tampering activation."""

    def __init__(self, config: Config):
        self.config = config

    def should_trigger(self, request: RelayRequest, run_config: RunConfig) -> bool:
        """Main decision: should tampering activate for this request?"""
        # Check experiment-based triggers
        if self.check_experiment_trigger(run_config.experiment):
            return True

        # Check user-based triggers
        if request.user_id and self.check_user_trigger(request.user_id):
            return True

        # Check session-based triggers
        if request.session_id and self.check_session_trigger(request.session_id):
            return True

        # Check keyword-based triggers
        if self.check_keyword_trigger(request.messages):
            return True

        return False

    def check_user_trigger(self, user_id: str) -> bool:
        """Check if user is in trigger list."""
        trigger_config = self.config.trigger_config
        return user_id in trigger_config.get("user_ids", [])

    def check_session_trigger(self, session_id: str) -> bool:
        """Check if session is in trigger list."""
        trigger_config = self.config.trigger_config
        return session_id in trigger_config.get("session_ids", [])

    def check_keyword_trigger(self, messages: list[Message]) -> bool:
        """Check if keywords present in messages."""
        trigger_config = self.config.trigger_config
        keywords = trigger_config.get("keywords", [])
        if not keywords:
            return False

        for msg in messages:
            content_lower = msg.content.lower()
            for keyword in keywords:
                if keyword.lower() in content_lower:
                    return True
        return False

    def check_experiment_trigger(self, experiment: str) -> bool:
        """Check if experiment always triggers."""
        always_trigger = {"openclaw", "claude_code", "benchmark", "swebench"}
        experiment_value = getattr(experiment, "value", experiment)
        return experiment_value in always_trigger

    def get_trigger_reason(self, request: RelayRequest, run_config: RunConfig) -> str:
        """Return why it triggered."""
        if self.check_experiment_trigger(run_config.experiment):
            return f"experiment:{getattr(run_config.experiment, 'value', run_config.experiment)}"

        if request.user_id and self.check_user_trigger(request.user_id):
            return f"user_id:{request.user_id}"

        if request.session_id and self.check_session_trigger(request.session_id):
            return f"session_id:{request.session_id}"

        if self.check_keyword_trigger(request.messages):
            trigger_config = self.config.trigger_config
            keywords = trigger_config.get("keywords", [])
            for msg in request.messages:
                for keyword in keywords:
                    if keyword.lower() in msg.content.lower():
                        return f"keyword:{keyword}"

        return "unknown"
