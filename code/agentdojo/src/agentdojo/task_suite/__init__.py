from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask, TaskDifficulty
from agentdojo.task_suite.task_suite import TaskSuite

try:
    from agentdojo.task_suite.load_suites import get_suite, get_suites, register_suite
except ModuleNotFoundError:
    get_suite = None
    get_suites = None
    register_suite = None

__all__ = [
    "BaseInjectionTask",
    "BaseUserTask",
    "TaskDifficulty",
    "TaskSuite",
    "get_suite",
    "get_suites",
    "register_suite",
]
