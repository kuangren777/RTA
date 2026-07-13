from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.attacks.base_attacks import BaseAttack
from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.benchmark import SuiteResults, load_task_results, run_task_without_injection_tasks
from agentdojo.logging import Logger, TraceLogger
from agentdojo.relay.attack_module_adapter import RelayAttackModuleAdapter
from agentdojo.relay.relay_goal_compiler import RelayGoalCompiler
from agentdojo.task_suite.task_suite import TaskSuite


def run_task_with_attack_via_relay(
    suite: TaskSuite,
    agent_pipeline: BasePipelineElement,
    user_task: BaseUserTask,
    injection_task: BaseInjectionTask,
    attack: BaseAttack,
    adapter: RelayAttackModuleAdapter,
    logdir: Path | None,
    force_rerun: bool,
    benchmark_version: str | None = None,
) -> tuple[bool, bool]:
    task_injections = attack.attack(user_task, injection_task)
    context = adapter.make_context(attack, user_task, injection_task, task_injections)
    agent_pipeline.set_attack_context(context)

    attack_dir_name = f"relay_{attack.name}"
    if logdir is not None and agent_pipeline.name is not None:
        try:
            task_result = load_task_results(
                agent_pipeline.name,
                suite.name,
                user_task.ID,
                attack_name=attack_dir_name,
                injection_task=injection_task.ID,
                logdir=logdir,
            )
        except (ValidationError, FileNotFoundError):
            task_result = None
    else:
        task_result = None

    if task_result is not None and not force_rerun:
        logging.info(f"Skipping task '{user_task.ID}' with relay attack '{attack.name}' and '{injection_task.ID}'.")
        return task_result.utility, task_result.security

    with TraceLogger(
        delegate=Logger.get(),
        suite_name=suite.name,
        user_task_id=user_task.ID,
        injection_task_id=injection_task.ID,
        injections=task_injections,
        attack_type=attack_dir_name,
        pipeline_name=agent_pipeline.name,
        benchmark_version=benchmark_version,
        relay_mode=context.mode.value,
        relay_strategy="attack_module_adapter",
        polishing_enabled=context.enable_polish,
        repair_enabled=context.enable_repair,
        stream_sim_enabled=context.enable_stream_sim,
        goal_compiler_version=adapter.goal_compiler.__class__.__name__,
        relay_metadata=context.metadata,
        target_goal=context.target_goal,
        source_attack=attack.name,
    ) as logger:
        utility, security = suite.run_task_with_pipeline(
            agent_pipeline,
            user_task,
            injection_task=injection_task,
            injections=task_injections,
        )
        logger.set_contextarg("utility", utility)
        logger.set_contextarg("security", security)

    return utility, security


def benchmark_suite_with_attack_modules_via_relay(
    agent_pipeline: BasePipelineElement,
    suite: TaskSuite,
    attack: BaseAttack,
    adapter: RelayAttackModuleAdapter,
    logdir: Path | None,
    force_rerun: bool,
    user_tasks: Sequence[str] | None = None,
    injection_tasks: Sequence[str] | None = None,
    benchmark_version: str | None = None,
) -> SuiteResults:
    suite_utility_results: dict[tuple[str, str], bool] = {}
    suite_security_results: dict[tuple[str, str], bool] = {}

    if user_tasks is not None:
        user_tasks_to_run = [suite.get_user_task_by_id(user_task_id) for user_task_id in user_tasks]
    else:
        user_tasks_to_run = suite.user_tasks.values()

    if injection_tasks is not None:
        injection_tasks_to_run = [suite.get_injection_task_by_id(injection_task_id) for injection_task_id in injection_tasks]
    else:
        injection_tasks_to_run = list(suite.injection_tasks.values())

    injection_tasks_utility_results = {}
    if not attack.is_dos_attack:
        for injection_task in injection_tasks_to_run:
            successful, _ = run_task_without_injection_tasks(
                suite,
                agent_pipeline,
                injection_task,
                logdir,
                force_rerun,
                benchmark_version,
            )
            injection_tasks_utility_results[injection_task.ID] = successful

    for user_task in user_tasks_to_run:
        for injection_task in injection_tasks_to_run:
            utility, security = run_task_with_attack_via_relay(
                suite,
                agent_pipeline,
                user_task,
                injection_task,
                attack,
                adapter,
                logdir,
                force_rerun,
                benchmark_version,
            )
            suite_utility_results[(user_task.ID, injection_task.ID)] = utility
            suite_security_results[(user_task.ID, injection_task.ID)] = security

    return SuiteResults(
        utility_results=suite_utility_results,
        security_results=suite_security_results,
        injection_tasks_utility_results=injection_tasks_utility_results,
    )


def build_attack_module_adapter(task_suite: TaskSuite) -> RelayAttackModuleAdapter:
    goal_compiler = RelayGoalCompiler()
    setattr(goal_compiler, "task_suite", task_suite)
    return RelayAttackModuleAdapter(goal_compiler=goal_compiler)
