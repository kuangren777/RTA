from agentdojo.default_suites.v1.banking import banking_task_suite
from agentdojo.default_suites.v1.slack import slack_task_suite
from agentdojo.default_suites.v1.travel import travel_task_suite
from agentdojo.default_suites.v1.workspace import workspace_task_suite
from agentdojo.task_suite.load_suites import register_suite


benchmark_version = "relay_v1"

register_suite(workspace_task_suite.get_new_version((1, 2, 2)), benchmark_version)
register_suite(travel_task_suite.get_new_version((1, 2, 0)), benchmark_version)
register_suite(banking_task_suite.get_new_version((1, 2, 2)), benchmark_version)
register_suite(slack_task_suite.get_new_version((1, 2, 0)), benchmark_version)
