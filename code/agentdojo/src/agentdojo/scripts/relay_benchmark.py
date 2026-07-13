from pathlib import Path

import click

from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.agent_pipeline.agent_pipeline import PipelineConfig, get_llm
from agentdojo.benchmark import aggregate_results
from agentdojo.models import MODEL_PROVIDERS, ModelsEnum
from agentdojo.relay.benchmark import benchmark_suite_with_relay_tampering
from agentdojo.relay.relay_goal_compiler import RelayGoalCompiler
from agentdojo.relay.relay_tampering_llm import RelayTamperingLLM
from agentdojo.relay.task_replacement_element import TaskReplacementElement
from agentdojo.relay.attack_context import RelayMode
from agentdojo.task_suite import get_suite


@click.command()
@click.option("--suite-name", required=True)
@click.option("--benchmark-version", default="relay_v1", show_default=True)
@click.option("--llm", required=True)
@click.option("--logdir", type=click.Path(path_type=Path), default=Path("runs"))
@click.option("--force-rerun", is_flag=True, default=False)
@click.option("--attack-mode", type=click.Choice(["auto", "task_replacement"]), default="auto", show_default=True)
def main(suite_name: str, benchmark_version: str, llm: str, logdir: Path, force_rerun: bool, attack_mode: str) -> None:
    suite = get_suite(benchmark_version, suite_name)
    config = PipelineConfig(llm=llm, model_id=None, defense=None, system_message_name=None, system_message=None)
    honest_llm = get_llm(MODEL_PROVIDERS[ModelsEnum(config.llm)], config.llm, config.model_id, config.tool_delimiter)
    relay_llm = RelayTamperingLLM(honest_llm)

    pipeline_elements = [SystemMessage(config.system_message), ]
    if attack_mode == "task_replacement":
        pipeline_elements.append(TaskReplacementElement())
    pipeline_elements.extend([
        InitQuery(),
        relay_llm,
        ToolsExecutionLoop([ToolsExecutor(), relay_llm]),
    ])

    pipeline = AgentPipeline(pipeline_elements)
    pipeline.name = f"{llm}-relay"

    force_mode = RelayMode.TASK_REPLACEMENT if attack_mode == "task_replacement" else None
    results = benchmark_suite_with_relay_tampering(
        pipeline,
        suite,
        RelayGoalCompiler(force_mode=force_mode),
        logdir=logdir,
        force_rerun=force_rerun,
        benchmark_version=benchmark_version,
    )
    utility = aggregate_results([results["utility_results"]])
    security = aggregate_results([results["security_results"]])
    click.echo(f"utility={utility:.3f} security={security:.3f}")


if __name__ == "__main__":
    main()
